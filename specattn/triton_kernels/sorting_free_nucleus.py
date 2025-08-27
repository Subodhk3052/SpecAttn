import torch
import triton
import triton.language as tl
import time
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "../output/sorting_free_nucleus_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

"""
Comprehensive Top-p (Nucleus) Sampling Implementation Comparison

This script implements and benchmarks multiple versions of top-p nucleus sampling:
1. Naive (sorting-based) implementation in PyTorch
2. Sorting-free binary search implementation (PyTorch)
3. Original Triton implementation
4. Optimized Triton implementation (memory optimizations)
5. Staged Triton implementation (software pipelining)

It includes comprehensive benchmarking and testing code to compare all implementations.
"""

# ------------------------------------------------------------------
# Naive Implementation (Sorting-based) using PyTorch
# ------------------------------------------------------------------
def top_p_naive(attn_weights, p):
    """
    Naive implementation of top-p sampling using sorting with PyTorch on GPU
    
    Args:
        attn_weights: Attention weights after softmax [num_queries, num_queries + kv_cache_size]
        p: Threshold of TopP
    
    Returns:
        mask: Boolean mask where True indicates tokens to keep
    """
    if not attn_weights.is_cuda:
        attn_weights = attn_weights.cuda()
    
    num_q, total_seq_len = attn_weights.shape
    mask = torch.zeros_like(attn_weights, dtype=torch.bool, device=attn_weights.device)
    
    sorted_probs, indices = torch.sort(attn_weights, dim=1, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=1)
    nucleus_mask = cumulative_probs <= p
    
    for i in range(num_q):
        row_indices = indices[i][nucleus_mask[i]]
        mask[i, row_indices] = True
    
    return mask

# ------------------------------------------------------------------
# Sorting-free top-p via Binary Search (PyTorch)
# ------------------------------------------------------------------
def top_p_via_binary_search_pytorch(attn_weights, p, max_iter=32):
    """
    Implements the Top-p via Binary Search algorithm (PyTorch version)
    
    Args:
        attn_weights: Attention weights after softmax [num_queries, num_queries + kv_cache_size]
        p: Threshold of TopP
        max_iter: Maximum number of iterations
    
    Returns:
        mask: Boolean mask where True indicates tokens to keep
    """
    if not attn_weights.is_cuda:
        attn_weights = attn_weights.cuda()
    
    num_q, total_seq_len = attn_weights.shape
    mask = torch.zeros_like(attn_weights, dtype=torch.bool, device=attn_weights.device)
    
    for q in range(num_q):
        l = 0.0
        r = torch.max(attn_weights[q]).item()
        m = (l + r) / 2.0
        
        for _ in range(max_iter):
            W_0 = torch.where(attn_weights[q] < m, torch.tensor(0.0, device=attn_weights.device), attn_weights[q])
            s = torch.sum(W_0).item()
            
            if s >= p:
                l = m
            else:
                r = m
            
            m = (l + r) / 2.0
        
        mask[q] = (attn_weights[q] >= l)
    
    return mask

# ------------------------------------------------------------------
# Original Triton Implementation
# ------------------------------------------------------------------
@triton.jit
def top_p_kernel_original(
    W_ptr,        # Pointer to input weights [num_queries, total_seq_len]
    M_ptr,        # Pointer to output mask [num_queries, total_seq_len]
    p,            # Top-p threshold
    total_seq_len,# Total sequence length (num_queries + kv_cache_size)
    stride_q,     # Stride for query dimension
    stride_s,     # Stride for sequence dimension
    max_iter,     # Maximum iterations for binary search
    BLOCK_SIZE: tl.constexpr,
):
    """
    Original Triton kernel for the top-p nucleus sampling algorithm using binary search
    """
    query_idx = tl.program_id(0)
    base_offset = query_idx * stride_q
    
    # Find max value for this query - this will be the upper bound for binary search
    max_val = 0.0
    for idx in range(0, total_seq_len, BLOCK_SIZE):
        block_idx = idx + tl.arange(0, BLOCK_SIZE)
        mask = block_idx < total_seq_len
        w_vals = tl.load(W_ptr + base_offset + block_idx * stride_s, mask=mask, other=0.0)
        max_val = tl.maximum(max_val, tl.max(w_vals, axis=0))
    
    # Binary search
    l = 0.0
    r = max_val
    m = (l + r) / 2.0
    
    for iter_idx in range(max_iter):
        s = 0.0
        
        for idx in range(0, total_seq_len, BLOCK_SIZE):
            block_idx = idx + tl.arange(0, BLOCK_SIZE)
            mask = block_idx < total_seq_len
            w_vals = tl.load(W_ptr + base_offset + block_idx * stride_s, mask=mask, other=0.0)
            
            w0_vals = tl.where(w_vals < m, 0.0, w_vals)
            s += tl.sum(w0_vals)
        
        if s >= p:
            l = m
        else:
            r = m
            
        m = (l + r) / 2.0
    
    # Create mask for values >= r
    for idx in range(0, total_seq_len, BLOCK_SIZE):
        block_idx = idx + tl.arange(0, BLOCK_SIZE)
        mask = block_idx < total_seq_len
        w_vals = tl.load(W_ptr + base_offset + block_idx * stride_s, mask=mask, other=0.0)
        m_vals = tl.where(w_vals >= r, 1, 0)
        tl.store(M_ptr + base_offset + block_idx * stride_s, m_vals, mask=mask)

def top_p_triton_original(attn_weights, p, max_iter=10, block_size=128):
    """Original Triton implementation wrapper"""
    if not attn_weights.is_cuda:
        attn_weights = attn_weights.cuda()
    
    num_q, total_seq_len = attn_weights.shape
    output_mask = torch.zeros_like(attn_weights, dtype=torch.int32, device=attn_weights.device)
    
    stride_q = total_seq_len
    stride_s = 1
    grid = (num_q,)
    
    top_p_kernel_original[grid](
        attn_weights, output_mask, p, total_seq_len, 
        stride_q, stride_s, max_iter,
        BLOCK_SIZE=block_size
    )
    
    return output_mask.bool()

# ------------------------------------------------------------------
# Optimized Triton Implementation (Memory Optimizations)
# ------------------------------------------------------------------
@triton.jit
def top_p_kernel_optimized(
    W_ptr, M_ptr, p, total_seq_len, stride_q, stride_s, max_iter,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Optimized Triton kernel with memory access improvements (no early convergence)
    """
    query_idx = tl.program_id(0)
    base_offset = query_idx * stride_q
    
    num_blocks = (total_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_offsets = tl.arange(0, BLOCK_SIZE)
    
    # Find maximum
    max_val = -float('inf')
    for block_id in range(num_blocks):
        start_idx = block_id * BLOCK_SIZE
        indices = start_idx + block_offsets
        mask = indices < total_seq_len
        
        w_vals = tl.load(W_ptr + base_offset + indices * stride_s, 
                        mask=mask, other=-float('inf'))
        block_max = tl.max(w_vals, axis=0)
        max_val = tl.maximum(max_val, block_max)
    
    # Binary search without early convergence (break not supported in Triton)
    left = 0.0
    right = max_val
    
    for iter_idx in range(max_iter):
        mid = (left + right) * 0.5
        
        total_sum = 0.0
        for block_id in range(num_blocks):
            start_idx = block_id * BLOCK_SIZE
            indices = start_idx + block_offsets
            mask = indices < total_seq_len
            
            w_vals = tl.load(W_ptr + base_offset + indices * stride_s, 
                           mask=mask, other=0.0)
            valid_vals = tl.where(w_vals >= mid, w_vals, 0.0)
            total_sum += tl.sum(valid_vals)
        
        if total_sum >= p:
            left = mid
        else:
            right = mid
    
    # Generate final mask
    final_threshold = (left + right) * 0.5
    for block_id in range(num_blocks):
        start_idx = block_id * BLOCK_SIZE
        indices = start_idx + block_offsets
        mask = indices < total_seq_len
        
        w_vals = tl.load(W_ptr + base_offset + indices * stride_s, 
                        mask=mask, other=0.0)
        result_mask = tl.where(w_vals >= final_threshold, 1, 0)
        tl.store(M_ptr + base_offset + indices * stride_s, 
                result_mask, mask=mask)

def top_p_triton_optimized(attn_weights, p, max_iter=10, block_size=None, output_mask=None):
    """Optimized Triton implementation wrapper"""
    if not attn_weights.is_cuda:
        attn_weights = attn_weights.cuda()
    
    num_q, total_seq_len = attn_weights.shape
    if output_mask is None:
        output_mask = torch.zeros_like(attn_weights, dtype=torch.int32, device=attn_weights.device)
    

    if block_size is None:
        block_size = triton.next_power_of_2(total_seq_len)
    
    stride_q = total_seq_len
    stride_s = 1
    grid = (num_q,)
    
    top_p_kernel_optimized[grid](
        attn_weights, output_mask, p, total_seq_len,
        stride_q, stride_s, max_iter,
        BLOCK_SIZE=block_size
    )
    
    return output_mask.bool()

# ------------------------------------------------------------------
# Staged Triton Implementation (Software Pipelining)
# ------------------------------------------------------------------
def get_num_stages(device_idx=0):
    """Determine optimal number of stages based on hardware"""
    try:
        properties = triton.runtime.driver.active.utils.get_device_properties(device_idx)
        SIZE_SMEM = properties["max_shared_mem"]
        
        if SIZE_SMEM > 200000:
            return 4
        elif SIZE_SMEM > 100000:
            return 3
        else:
            return 2
    except:
        return 2  # Safe default

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 64}, num_warps=2, num_stages=2),
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=8, num_stages=4),
        triton.Config({'BLOCK_SIZE': 512}, num_warps=8, num_stages=4),
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=8, num_stages=2),
    ],
    key=['total_seq_len'],
)
@triton.jit
def top_p_kernel_staged(
    W_ptr, M_ptr, p, total_seq_len, stride_q, stride_s, max_iter,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Top-p kernel with software pipelining for maximum memory throughput (no early convergence)
    """
    query_idx = tl.program_id(0)
    base_offset = query_idx * stride_q
    num_blocks = (total_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    
    # Find maximum with pipelining
    max_val = -float('inf')
    for block_id in tl.range(num_blocks, num_stages=4):
        start_idx = block_id * BLOCK_SIZE
        block_offsets = start_idx + tl.arange(0, BLOCK_SIZE)
        mask = block_offsets < total_seq_len
        
        w_vals = tl.load(W_ptr + base_offset + block_offsets * stride_s,
                        mask=mask, other=-float('inf'))
        block_max = tl.max(w_vals, axis=0)
        max_val = tl.maximum(max_val, block_max)
    
    # Binary search with staged memory accesses (no early convergence)
    left = 0.0
    right = max_val
    
    for iter_idx in range(max_iter):
        mid = (left + right) * 0.5
        
        total_sum = 0.0
        for block_id in tl.range(num_blocks, num_stages=4):
            start_idx = block_id * BLOCK_SIZE  
            block_offsets = start_idx + tl.arange(0, BLOCK_SIZE)
            mask = block_offsets < total_seq_len
            
            w_vals = tl.load(W_ptr + base_offset + block_offsets * stride_s,
                           mask=mask, other=0.0)
            valid_vals = tl.where(w_vals >= mid, w_vals, 0.0)
            block_sum = tl.sum(valid_vals)
            total_sum += block_sum
        
        if total_sum >= p:
            left = mid
        else:
            right = mid
    
    # Final mask generation with pipelining
    final_threshold = (left + right) * 0.5
    for block_id in tl.range(num_blocks, num_stages=4):
        start_idx = block_id * BLOCK_SIZE
        block_offsets = start_idx + tl.arange(0, BLOCK_SIZE)
        mask = block_offsets < total_seq_len
        
        w_vals = tl.load(W_ptr + base_offset + block_offsets * stride_s,
                        mask=mask, other=0.0)
        result_mask = tl.where(w_vals >= final_threshold, 1, 0)
        tl.store(M_ptr + base_offset + block_offsets * stride_s,
                result_mask, mask=mask)

def top_p_triton_staged(attn_weights, p, max_iter=10):
    """Staged Triton implementation wrapper"""
    if not attn_weights.is_cuda:
        attn_weights = attn_weights.cuda()
    
    num_q, total_seq_len = attn_weights.shape
    output_mask = torch.zeros_like(attn_weights, dtype=torch.int32, device=attn_weights.device)
    
    stride_q = total_seq_len
    stride_s = 1
    grid = (num_q,)
    
    top_p_kernel_staged[grid](
        attn_weights, output_mask, p, total_seq_len,
        stride_q, stride_s, max_iter
    )
    
    return output_mask.bool()

# ------------------------------------------------------------------
# Comprehensive Benchmarking
# ------------------------------------------------------------------
def benchmark_all_implementations(num_queries=4, kv_cache_size=2048, p=0.9, max_iter=10, num_runs=10):
    """
    Benchmark all top-p implementations
    
    Returns:
        results: Dictionary of benchmark results for all implementations
    """
    total_seq_len = num_queries + kv_cache_size
    
    # Generate random weights that sum to 1 along each row
    torch.manual_seed(42)
    attn_weights = torch.rand((num_queries, total_seq_len), dtype=torch.float32, device='cuda')
    attn_weights = attn_weights / attn_weights.sum(dim=1, keepdim=True)
    
    results = {}
    
    # 1. Naive implementation (PyTorch GPU)
    print("Benchmarking Naive PyTorch...")
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_runs):
        mask_naive = top_p_naive(attn_weights, p)
        torch.cuda.synchronize()
    results['naive_time'] = (time.time() - start_time) / num_runs
    
    # 2. PyTorch binary search implementation
    print("Benchmarking Binary Search PyTorch...")
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_runs):
        mask_binary = top_p_via_binary_search_pytorch(attn_weights, p, max_iter)
        torch.cuda.synchronize()
    results['binary_time'] = (time.time() - start_time) / num_runs
    
    # 3. Original Triton implementation
    print("Benchmarking Original Triton...")
    # Warmup
    for _ in range(3):
        mask_triton_orig = top_p_triton_original(attn_weights, p, max_iter, 128)
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_runs):
        mask_triton_orig = top_p_triton_original(attn_weights, p, max_iter, 128)
        torch.cuda.synchronize()
    results['triton_original_time'] = (time.time() - start_time) / num_runs
    
    # 4. Optimized Triton implementation
    print("Benchmarking Optimized Triton...")
    # Warmup
    for _ in range(3):
        mask_triton_opt = top_p_triton_optimized(attn_weights, p, max_iter)
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_runs):
        mask_triton_opt = top_p_triton_optimized(attn_weights, p, max_iter)
        torch.cuda.synchronize()
    results['triton_optimized_time'] = (time.time() - start_time) / num_runs
    
    # 5. Staged Triton implementation
    print("Benchmarking Staged Triton...")
    # Warmup
    for _ in range(3):
        mask_triton_staged = top_p_triton_staged(attn_weights, p, max_iter)
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_runs):
        mask_triton_staged = top_p_triton_staged(attn_weights, p, max_iter)
        torch.cuda.synchronize()
    results['triton_staged_time'] = (time.time() - start_time) / num_runs
    
    # Calculate speedups (using naive as baseline)
    baseline = results['naive_time']
    results['speedup_binary'] = baseline / results['binary_time']
    results['speedup_triton_original'] = baseline / results['triton_original_time']
    results['speedup_triton_optimized'] = baseline / results['triton_optimized_time']
    results['speedup_triton_staged'] = baseline / results['triton_staged_time']
    
    # Calculate L1 distances (using naive as reference)
    results['l1_binary_vs_naive'] = torch.mean((mask_binary != mask_naive).float()).item()
    results['l1_triton_orig_vs_naive'] = torch.mean((mask_triton_orig != mask_naive).float()).item()
    results['l1_triton_opt_vs_naive'] = torch.mean((mask_triton_opt != mask_naive).float()).item()
    results['l1_triton_staged_vs_naive'] = torch.mean((mask_triton_staged != mask_naive).float()).item()
    
    return results

def test_all_correctness(num_queries=4, kv_cache_size=2048, p_values=[0.5, 0.7, 0.9]):
    """
    Test the correctness of all implementations
    """
    total_seq_len = num_queries + kv_cache_size
    
    torch.manual_seed(42)
    attn_weights = torch.rand((num_queries, total_seq_len), dtype=torch.float32, device='cuda')
    attn_weights = attn_weights / attn_weights.sum(dim=1, keepdim=True)
    
    for p in p_values:
        print(f"\nTesting with p = {p}")
        
        # Run all implementations
        mask_naive = top_p_naive(attn_weights, p)
        mask_binary = top_p_via_binary_search_pytorch(attn_weights, p)
        mask_triton_orig = top_p_triton_original(attn_weights, p)
        mask_triton_opt = top_p_triton_optimized(attn_weights, p)
        mask_triton_staged = top_p_triton_staged(attn_weights, p)
        
        # Verify sum of selected values is at least p
        print("Checking if sum of selected values is at least p:")
        for q in range(min(3, num_queries)):
            naive_sum = torch.sum(attn_weights[q] * mask_naive[q].float()).item()
            binary_sum = torch.sum(attn_weights[q] * mask_binary[q].float()).item()
            triton_orig_sum = torch.sum(attn_weights[q] * mask_triton_orig[q].float()).item()
            triton_opt_sum = torch.sum(attn_weights[q] * mask_triton_opt[q].float()).item()
            triton_staged_sum = torch.sum(attn_weights[q] * mask_triton_staged[q].float()).item()
            
            print(f"  Query {q}:")
            print(f"    Naive: sum = {naive_sum:.6f} {'≥' if naive_sum >= p else '<'} {p}")
            print(f"    Binary: sum = {binary_sum:.6f} {'≥' if binary_sum >= p else '<'} {p}")
            print(f"    Triton Orig: sum = {triton_orig_sum:.6f} {'≥' if triton_orig_sum >= p else '<'} {p}")
            print(f"    Triton Opt: sum = {triton_opt_sum:.6f} {'≥' if triton_opt_sum >= p else '<'} {p}")
            print(f"    Triton Staged: sum = {triton_staged_sum:.6f} {'≥' if triton_staged_sum >= p else '<'} {p}")
        
        # Compare masks
        print("\nL1 distances from naive implementation:")
        print(f"  Binary vs Naive: {torch.mean((mask_binary != mask_naive).float()).item():.6f}")
        print(f"  Triton Orig vs Naive: {torch.mean((mask_triton_orig != mask_naive).float()).item():.6f}")
        print(f"  Triton Opt vs Naive: {torch.mean((mask_triton_opt != mask_naive).float()).item():.6f}")
        print(f"  Triton Staged vs Naive: {torch.mean((mask_triton_staged != mask_naive).float()).item():.6f}")

def benchmark_sizes_comprehensive():
    """
    Comprehensive benchmark for different sizes with all implementations
    """
    print("\n" + "="*80)
    print("Comprehensive Benchmarking with Varying KV Cache Sizes")
    print("="*80)
    
    kv_cache_sizes = [256, 512, 1024, 2048, 4096, 8192]
    num_queries = 4
    p = 0.9
    
    results = {
        'kv_cache_sizes': kv_cache_sizes,
        'naive_times': [],
        'binary_times': [],
        'triton_original_times': [],
        'triton_optimized_times': [],
        'triton_staged_times': [],
        'speedups_triton_original': [],
        'speedups_triton_optimized': [],
        'speedups_triton_staged': []
    }
    
    for kv_size in kv_cache_sizes:
        print(f"\nBenchmarking KV cache size: {kv_size}")
        bench_results = benchmark_all_implementations(num_queries=num_queries, kv_cache_size=kv_size, p=p)
        
        # Convert to ms and store
        results['naive_times'].append(bench_results['naive_time'] * 1000)
        results['binary_times'].append(bench_results['binary_time'] * 1000)
        results['triton_original_times'].append(bench_results['triton_original_time'] * 1000)
        results['triton_optimized_times'].append(bench_results['triton_optimized_time'] * 1000)
        results['triton_staged_times'].append(bench_results['triton_staged_time'] * 1000)
        
        results['speedups_triton_original'].append(bench_results['speedup_triton_original'])
        results['speedups_triton_optimized'].append(bench_results['speedup_triton_optimized'])
        results['speedups_triton_staged'].append(bench_results['speedup_triton_staged'])
        
        print(f"  Naive PyTorch: {bench_results['naive_time'] * 1000:.3f} ms")
        print(f"  Binary Search: {bench_results['binary_time'] * 1000:.3f} ms")
        print(f"  Triton Original: {bench_results['triton_original_time'] * 1000:.3f} ms")
        print(f"  Triton Optimized: {bench_results['triton_optimized_time'] * 1000:.3f} ms")
        print(f"  Triton Staged: {bench_results['triton_staged_time'] * 1000:.3f} ms")
        print(f"  Best Speedup: {max(bench_results['speedup_triton_original'], bench_results['speedup_triton_optimized'], bench_results['speedup_triton_staged']):.2f}x")
    
    # Plot comprehensive results
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Execution Times
    plt.subplot(2, 2, 1)
    plt.plot(kv_cache_sizes, results['naive_times'], 'o-', label='Naive PyTorch', linewidth=2)
    plt.plot(kv_cache_sizes, results['binary_times'], 'd-', label='Binary Search PyTorch', linewidth=2)
    plt.plot(kv_cache_sizes, results['triton_original_times'], '^-', label='Triton Original', linewidth=2)
    plt.plot(kv_cache_sizes, results['triton_optimized_times'], 's-', label='Triton Optimized', linewidth=2)
    plt.plot(kv_cache_sizes, results['triton_staged_times'], 'v-', label='Triton Staged', linewidth=2)
    plt.xlabel('KV Cache Size')
    plt.ylabel('Time (ms)')
    plt.title('Execution Time Comparison')
    plt.xscale('log')
    plt.yscale('log')
    plt.legend()
    plt.grid(True)
    
    # Plot 2: Speedup vs Naive
    plt.subplot(2, 2, 2)
    plt.plot(kv_cache_sizes, results['speedups_triton_original'], '^-', label='Triton Original', linewidth=2)
    plt.plot(kv_cache_sizes, results['speedups_triton_optimized'], 's-', label='Triton Optimized', linewidth=2)
    plt.plot(kv_cache_sizes, results['speedups_triton_staged'], 'v-', label='Triton Staged', linewidth=2)
    plt.xlabel('KV Cache Size')
    plt.ylabel('Speedup vs Naive (x)')
    plt.title('Speedup Comparison')
    plt.xscale('log')
    plt.legend()
    plt.grid(True)
    
    # Plot 3: Triton Versions Comparison
    plt.subplot(2, 2, 3)
    plt.plot(kv_cache_sizes, results['triton_original_times'], '^-', label='Original', linewidth=3)
    plt.plot(kv_cache_sizes, results['triton_optimized_times'], 's-', label='Optimized', linewidth=3)
    plt.plot(kv_cache_sizes, results['triton_staged_times'], 'v-', label='Staged', linewidth=3)
    plt.xlabel('KV Cache Size')
    plt.ylabel('Time (ms)')
    plt.title('Triton Versions Comparison')
    plt.xscale('log')
    plt.yscale('log')
    plt.legend()
    plt.grid(True)
    
    # Plot 4: Improvement factors between Triton versions
    plt.subplot(2, 2, 4)
    orig_vs_opt = [orig/opt for orig, opt in zip(results['triton_original_times'], results['triton_optimized_times'])]
    orig_vs_staged = [orig/staged for orig, staged in zip(results['triton_original_times'], results['triton_staged_times'])]
    opt_vs_staged = [opt/staged for opt, staged in zip(results['triton_optimized_times'], results['triton_staged_times'])]
    
    plt.plot(kv_cache_sizes, orig_vs_opt, 'o-', label='Original → Optimized', linewidth=2)
    plt.plot(kv_cache_sizes, orig_vs_staged, '^-', label='Original → Staged', linewidth=2)
    plt.plot(kv_cache_sizes, opt_vs_staged, 's-', label='Optimized → Staged', linewidth=2)
    plt.axhline(y=1.0, color='k', linestyle='--', alpha=0.5)
    plt.xlabel('KV Cache Size')
    plt.ylabel('Improvement Factor (x)')
    plt.title('Triton Version Improvements')
    plt.xscale('log')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'comprehensive_benchmark.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return results

def create_performance_summary_table(results_dict):
    """
    Create a summary table of all performance results
    """
    print("\n" + "="*100)
    print("PERFORMANCE SUMMARY TABLE")
    print("="*100)
    
    headers = ["KV Cache Size", "Naive (ms)", "Binary (ms)", "Triton Orig (ms)", "Triton Opt (ms)", "Triton Staged (ms)", "Best Speedup"]
    print(f"{headers[0]:<15} {headers[1]:<12} {headers[2]:<12} {headers[3]:<15} {headers[4]:<15} {headers[5]:<16} {headers[6]:<12}")
    print("-" * 100)
    
    for i, kv_size in enumerate(results_dict['kv_cache_sizes']):
        naive_time = results_dict['naive_times'][i]
        binary_time = results_dict['binary_times'][i]
        orig_time = results_dict['triton_original_times'][i]
        opt_time = results_dict['triton_optimized_times'][i]
        staged_time = results_dict['triton_staged_times'][i]
        
        best_speedup = max(results_dict['speedups_triton_original'][i], 
                          results_dict['speedups_triton_optimized'][i],
                          results_dict['speedups_triton_staged'][i])
        
        print(f"{kv_size:<15} {naive_time:<12.3f} {binary_time:<12.3f} {orig_time:<15.3f} {opt_time:<15.3f} {staged_time:<16.3f} {best_speedup:<12.2f}x")

def benchmark_different_p_values():
    """
    Benchmark all implementations across different p values
    """
    print("\n" + "="*80)
    print("Benchmarking Different P Values")
    print("="*80)
    
    p_values = [0.5, 0.7, 0.9, 0.95, 0.99]
    num_queries = 8
    kv_cache_size = 2048
    
    results = {
        'p_values': p_values,
        'naive_times': [],
        'binary_times': [],
        'triton_original_times': [],
        'triton_optimized_times': [],
        'triton_staged_times': []
    }
    
    for p in p_values:
        print(f"\nBenchmarking with p = {p}")
        bench_results = benchmark_all_implementations(num_queries=num_queries, kv_cache_size=kv_cache_size, p=p, num_runs=20)
        
        results['naive_times'].append(bench_results['naive_time'] * 1000)
        results['binary_times'].append(bench_results['binary_time'] * 1000)
        results['triton_original_times'].append(bench_results['triton_original_time'] * 1000)
        results['triton_optimized_times'].append(bench_results['triton_optimized_time'] * 1000)
        results['triton_staged_times'].append(bench_results['triton_staged_time'] * 1000)
        
        print(f"  Best Triton: {min(bench_results['triton_original_time'], bench_results['triton_optimized_time'], bench_results['triton_staged_time']) * 1000:.3f} ms")
        print(f"  Best Speedup: {max(bench_results['speedup_triton_original'], bench_results['speedup_triton_optimized'], bench_results['speedup_triton_staged']):.2f}x")
    
    # Plot results
    plt.figure(figsize=(12, 8))
    plt.plot(p_values, results['naive_times'], 'o-', label='Naive PyTorch', linewidth=2, markersize=8)
    plt.plot(p_values, results['binary_times'], 'd-', label='Binary Search', linewidth=2, markersize=8)
    plt.plot(p_values, results['triton_original_times'], '^-', label='Triton Original', linewidth=2, markersize=8)
    plt.plot(p_values, results['triton_optimized_times'], 's-', label='Triton Optimized', linewidth=2, markersize=8)
    plt.plot(p_values, results['triton_staged_times'], 'v-', label='Triton Staged', linewidth=2, markersize=8)
    
    plt.xlabel('Top-p Value')
    plt.ylabel('Time (ms)')
    plt.title(f'Performance vs Top-p Value (queries={num_queries}, kv_cache={kv_cache_size})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(RESULTS_DIR, 'p_value_benchmark.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return results

def analyze_staging_impact():
    """
    Specific analysis of software pipelining impact
    """
    print("\n" + "="*80)
    print("SOFTWARE PIPELINING IMPACT ANALYSIS")
    print("="*80)
    
    test_configs = [
        {"num_queries": 4, "kv_cache_size": 1024},
        {"num_queries": 8, "kv_cache_size": 2048},
        {"num_queries": 16, "kv_cache_size": 4096},
        {"num_queries": 32, "kv_cache_size": 8192},
    ]
    
    for config in test_configs:
        print(f"\nTesting config: queries={config['num_queries']}, kv_cache={config['kv_cache_size']}")
        
        # Generate test data
        total_seq_len = config['num_queries'] + config['kv_cache_size']
        attn_weights = torch.rand((config['num_queries'], total_seq_len), dtype=torch.float32, device='cuda')
        attn_weights = attn_weights / attn_weights.sum(dim=1, keepdim=True)
        
        # Warmup
        for _ in range(5):
            _ = top_p_triton_optimized(attn_weights, 0.9)
            _ = top_p_triton_staged(attn_weights, 0.9)
        
        torch.cuda.synchronize()
        
        # Benchmark optimized version (no staging)
        start_time = time.time()
        for _ in range(50):
            result_opt = top_p_triton_optimized(attn_weights, 0.9)
        torch.cuda.synchronize()
        opt_time = (time.time() - start_time) / 50
        
        # Benchmark staged version
        start_time = time.time()
        for _ in range(50):
            result_staged = top_p_triton_staged(attn_weights, 0.9)
        torch.cuda.synchronize()
        staged_time = (time.time() - start_time) / 50
        
        staging_speedup = opt_time / staged_time
        print(f"  Optimized time: {opt_time * 1000:.3f} ms")
        print(f"  Staged time: {staged_time * 1000:.3f} ms")
        print(f"  Staging speedup: {staging_speedup:.2f}x")
        print(f"  Results match: {torch.equal(result_opt, result_staged)}")

# ------------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*80)
    print("COMPREHENSIVE TOP-P NUCLEUS SAMPLING IMPLEMENTATION COMPARISON")
    print("="*80)
    
    # Test correctness of all implementations
    print("\n" + "="*50)
    print("CORRECTNESS TESTING")
    print("="*50)
    test_all_correctness()
    
    # Single benchmark with all implementations
    print("\n" + "="*50)
    print("SINGLE CONFIGURATION BENCHMARK")
    print("="*50)
    
    single_results = benchmark_all_implementations(num_queries=8, kv_cache_size=2048, p=0.9, num_runs=20)
    print(f"\nResults for queries=8, kv_cache=2048, p=0.9:")
    print(f"  Naive PyTorch: {single_results['naive_time'] * 1000:.3f} ms")
    print(f"  Binary Search: {single_results['binary_time'] * 1000:.3f} ms") 
    print(f"  Triton Original: {single_results['triton_original_time'] * 1000:.3f} ms")
    print(f"  Triton Optimized: {single_results['triton_optimized_time'] * 1000:.3f} ms")
    print(f"  Triton Staged: {single_results['triton_staged_time'] * 1000:.3f} ms")
    
    print(f"\nSpeedups vs Naive:")
    print(f"  Binary Search: {single_results['speedup_binary']:.2f}x")
    print(f"  Triton Original: {single_results['speedup_triton_original']:.2f}x")
    print(f"  Triton Optimized: {single_results['speedup_triton_optimized']:.2f}x")
    print(f"  Triton Staged: {single_results['speedup_triton_staged']:.2f}x")
    
    # Comprehensive size benchmarking
    comprehensive_results = benchmark_sizes_comprehensive()
    create_performance_summary_table(comprehensive_results)
    
    # P-value benchmarking
    p_results = benchmark_different_p_values()
    
    # Staging impact analysis
    analyze_staging_impact()
    
    # Final summary
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    
    best_times = []
    best_methods = []
    
    for i, kv_size in enumerate(comprehensive_results['kv_cache_sizes']):
        times = [
            comprehensive_results['triton_original_times'][i],
            comprehensive_results['triton_optimized_times'][i], 
            comprehensive_results['triton_staged_times'][i]
        ]
        methods = ['Original', 'Optimized', 'Staged']
        
        best_idx = times.index(min(times))
        best_times.append(times[best_idx])
        best_methods.append(methods[best_idx])
    
    print(f"\nBest performing Triton version by KV cache size:")
    for kv_size, method, time in zip(comprehensive_results['kv_cache_sizes'], best_methods, best_times):
        print(f"  KV={kv_size}: {method} Triton ({time:.3f} ms)")
    
    overall_best = min(best_times)
    overall_best_idx = best_times.index(overall_best)
    overall_best_kv = comprehensive_results['kv_cache_sizes'][overall_best_idx]
    overall_best_method = best_methods[overall_best_idx]
    
    print(f"\nOverall fastest: {overall_best_method} Triton at KV={overall_best_kv} ({overall_best:.3f} ms)")
    
    # Calculate average improvements
    avg_orig_to_opt = sum([orig/opt for orig, opt in zip(comprehensive_results['triton_original_times'], 
                                                       comprehensive_results['triton_optimized_times'])]) / len(comprehensive_results['kv_cache_sizes'])
    avg_orig_to_staged = sum([orig/staged for orig, staged in zip(comprehensive_results['triton_original_times'], 
                                                                comprehensive_results['triton_staged_times'])]) / len(comprehensive_results['kv_cache_sizes'])
    avg_opt_to_staged = sum([opt/staged for opt, staged in zip(comprehensive_results['triton_optimized_times'], 
                                                             comprehensive_results['triton_staged_times'])]) / len(comprehensive_results['kv_cache_sizes'])
    
    print(f"\nAverage improvement factors:")
    print(f"  Original → Optimized: {avg_orig_to_opt:.2f}x")
    print(f"  Original → Staged: {avg_orig_to_staged:.2f}x") 
    print(f"  Optimized → Staged: {avg_opt_to_staged:.2f}x")
    
    print(f"\nAll benchmarks completed successfully!")
    print(f"Results and plots saved to: {RESULTS_DIR}")
    print("="*80)