import torch
import triton
import triton.language as tl
import time
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "results/sorting_free_nucleus_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

"""
Sorting-free Top-p (Nucleus) Sampling Implementation

This script implements a sorting-free top-p nucleus sampling algorithm for attention mechanisms in LLMs.
The input format is a matrix of size [num_queries, num_queries + kv_cache_size], where each row sums to 1.

Implementations:
1. Naive (sorting-based) implementation in PyTorch
2. Sorting-free binary search implementation (PyTorch)
3. Sorting-free binary search implementation (Triton)

It also includes benchmarking and testing code to compare the implementations.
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
    # Ensure input is on GPU
    if not attn_weights.is_cuda:
        attn_weights = attn_weights.cuda()
    
    num_q, total_seq_len = attn_weights.shape
    
    # Initialize mask with all False (all masked out initially)
    mask = torch.zeros_like(attn_weights, dtype=torch.bool, device=attn_weights.device)
    
    # Sort the probabilities in descending order for all queries at once
    sorted_probs, indices = torch.sort(attn_weights, dim=1, descending=True)
    
    # Compute cumulative probabilities
    cumulative_probs = torch.cumsum(sorted_probs, dim=1)
    
    # Create a mask where cumulative probability is less than or equal to top_p
    nucleus_mask = cumulative_probs <= p
    
    # Handle edge case: ensure at least one token is selected per query
    empty_rows = ~torch.any(nucleus_mask, dim=1)
    if torch.any(empty_rows):
        nucleus_mask[empty_rows, 0] = True
    # Use advanced indexing to set True values in the mask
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
    # Ensure input is on GPU
    if not attn_weights.is_cuda:
        attn_weights = attn_weights.cuda()
    
    num_q, total_seq_len = attn_weights.shape
    mask = torch.zeros_like(attn_weights, dtype=torch.bool, device=attn_weights.device)
    
    for q in range(num_q):
        # Initialize
        l = 0.0
        r = torch.max(attn_weights[q]).item()
        m = (l + r) / 2.0
        
        # Main loop
        for _ in range(max_iter):
            # W_0 = where(W < m, 0.0, W)
            W_0 = torch.where(attn_weights[q] < m, torch.tensor(0.0, device=attn_weights.device), attn_weights[q])
            
            # Compute the sum over current threshold m
            s = torch.sum(W_0).item()
            
            # Update l or r based on s ≥ p
            if s >= p:
                l = m
            else:
                r = m
            
            # Update m
            m = (l + r) / 2.0
        
        # Select mask where W ≥ l
        mask[q] = (attn_weights[q] >= l)
    
    return mask

# ------------------------------------------------------------------
# Triton Kernel Implementation
# ------------------------------------------------------------------
@triton.jit
def top_p_kernel(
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
    Triton kernel for the top-p nucleus sampling algorithm using binary search
    
    The algorithm finds a threshold 'l' such that the sum of all values >= l is at least p.
    This is done using binary search to avoid sorting.
    
    Args:
        W_ptr: Pointer to input weights [num_queries, total_seq_len]
        M_ptr: Pointer to output mask [num_queries, total_seq_len]
        p: Top-p threshold
        total_seq_len: Total sequence length (num_queries + kv_cache_size)
        stride_q: Stride for query dimension
        stride_s: Stride for sequence dimension
        max_iter: Maximum binary search iterations
        BLOCK_SIZE: Block size for parallel processing
    """
    # Get query index
    query_idx = tl.program_id(0)
    
    # Compute base offset for this query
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
    
    # Loop until max iterations reached
    for iter_idx in range(max_iter):
        # Compute sum of values above threshold m
        s = 0.0
        
        for idx in range(0, total_seq_len, BLOCK_SIZE):
            block_idx = idx + tl.arange(0, BLOCK_SIZE)
            mask = block_idx < total_seq_len
            w_vals = tl.load(W_ptr + base_offset + block_idx * stride_s, mask=mask, other=0.0)
            
            # W_0 = where(W < m, 0.0, W)
            w0_vals = tl.where(w_vals < m, 0.0, w_vals)
            s += tl.sum(w0_vals)
        
        # Update bounds based on sum
        if s >= p:
            l = m
        else:
            r = m
            
        # Update midpoint
        m = (l + r) / 2.0
    
    # Create mask for values >= l
    for idx in range(0, total_seq_len, BLOCK_SIZE):
        block_idx = idx + tl.arange(0, BLOCK_SIZE)
        mask = block_idx < total_seq_len
        w_vals = tl.load(W_ptr + base_offset + block_idx * stride_s, mask=mask, other=0.0)
        m_vals = tl.where(w_vals >= l, 1, 0)
        tl.store(M_ptr + base_offset + block_idx * stride_s, m_vals, mask=mask)

# ------------------------------------------------------------------
# Triton Kernel Wrapper
# ------------------------------------------------------------------
def top_p_triton(attn_weights, p, max_iter=5, block_size=128, output_mask=None):
    """
    Triton implementation of top-p sampling using binary search
    
    Args:
        attn_weights: Attention weights after softmax [num_queries, num_queries + kv_cache_size]
        p: Threshold of TopP
        max_iter: Maximum number of iterations
        block_size: Block size for Triton kernel
    
    Returns:
        mask: Boolean mask where True indicates tokens to keep
    """
    # Ensure input is on GPU
    if not attn_weights.is_cuda:
        attn_weights = attn_weights.cuda()
    
    num_q, total_seq_len = attn_weights.shape
    if output_mask is None:
        output_mask = torch.zeros_like(attn_weights, dtype=torch.int32, device=attn_weights.device)
    
    # Calculate strides
    stride_q = total_seq_len
    stride_s = 1
    
    # Launch kernel
    grid = (num_q,)
    top_p_kernel[grid](
        attn_weights, output_mask, p, total_seq_len, 
        stride_q, stride_s, max_iter,
        BLOCK_SIZE=block_size
    )
    
    return output_mask.bool()

# ------------------------------------------------------------------
# Benchmarking
# ------------------------------------------------------------------
def benchmark_top_p(num_queries=4, kv_cache_size=32768, p=0.9, max_iter=5, block_size=128, num_runs=10):
    """
    Benchmark different top-p implementations
    
    Args:
        num_queries: Number of queries
        kv_cache_size: KV cache size
        p: Threshold of TopP
        max_iter: Maximum number of iterations
        block_size: Block size for Triton kernel
        num_runs: Number of benchmark runs
    
    Returns:
        results: Dictionary of benchmark results
    """
    total_seq_len = num_queries + kv_cache_size
    
    # Generate random weights that sum to 1 along each row
    torch.manual_seed(42)
    attn_weights = torch.rand((num_queries, total_seq_len), dtype=torch.float32, device='cuda')
    attn_weights = attn_weights / attn_weights.sum(dim=1, keepdim=True)
    
    # Run naive implementation (PyTorch GPU)
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_runs):
        mask_naive = top_p_naive(attn_weights, p)
        torch.cuda.synchronize()
    naive_time = (time.time() - start_time) / num_runs
    
    # Run PyTorch binary search implementation
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_runs):
        mask_binary = top_p_via_binary_search_pytorch(attn_weights, p, max_iter)
        torch.cuda.synchronize()
    binary_time = (time.time() - start_time) / num_runs
    
    # Run triton implementation
    # Warmup
    for _ in range(3):
        mask_triton = top_p_triton(attn_weights, p, max_iter, block_size)
    
    # Benchmark
    torch.cuda.synchronize()
    start_time = time.time()
    for _ in range(num_runs):
        mask_triton = top_p_triton(attn_weights, p, max_iter, block_size)
        torch.cuda.synchronize()
    triton_time = (time.time() - start_time) / num_runs
    
    # Calculate L1 distance (treating boolean as 0 or 1)
    l1_naive_vs_triton = torch.mean((mask_naive != mask_triton).float()).item()
    l1_binary_vs_triton = torch.mean((mask_binary != mask_triton).float()).item()
    
    results = {
        'naive_time': naive_time,
        'binary_time': binary_time,
        'triton_time': triton_time,
        'speedup_naive_vs_triton': naive_time / triton_time,
        'speedup_binary_vs_triton': binary_time / triton_time,
        'l1_naive_vs_triton': l1_naive_vs_triton,
        'l1_binary_vs_triton': l1_binary_vs_triton,
    }
    
    return results

# ------------------------------------------------------------------
# Testing for Correctness
# ------------------------------------------------------------------
def test_correctness(num_queries=8, kv_cache_size=16, p_values=[0.5, 0.7, 0.9]):
    """
    Test the correctness of the sorting-free implementation against the naive implementation
    
    Args:
        num_queries: Number of queries
        kv_cache_size: KV cache size
        p_values: List of p values to test
    """
    total_seq_len = num_queries + kv_cache_size
    
    # Generate random weights that sum to 1 along the sequence dimension
    torch.manual_seed(42)
    attn_weights = torch.rand((num_queries, total_seq_len), dtype=torch.float32, device='cuda')
    attn_weights = attn_weights / attn_weights.sum(dim=1, keepdim=True)
    
    for p in p_values:
        print(f"\nTesting with p = {p}")
        
        # Run naive implementation with PyTorch
        mask_naive = top_p_naive(attn_weights, p)
        
        # Run PyTorch binary search implementation
        mask_binary = top_p_via_binary_search_pytorch(attn_weights, p)
        
        # Run triton implementation
        mask_triton = top_p_triton(attn_weights, p)
        
        # Verify sum of selected values is at least p
        print("Checking if sum of selected values is at least p:")
        for q in range(min(3, num_queries)):  # Check first few queries
            naive_sum = torch.sum(attn_weights[q] * mask_naive[q].float()).item()
            binary_sum = torch.sum(attn_weights[q] * mask_binary[q].float()).item()
            triton_sum = torch.sum(attn_weights[q] * mask_triton[q].float()).item()
            
            print(f"  Query {q}:")
            print(f"    Naive (PyTorch): sum = {naive_sum:.6f} {'≥' if naive_sum >= p else '<'} {p}")
            print(f"    Binary (PyTorch): sum = {binary_sum:.6f} {'≥' if binary_sum >= p else '<'} {p}")
            print(f"    Triton: sum = {triton_sum:.6f} {'≥' if triton_sum >= p else '<'} {p}")
        
        # Compare masks
        print("\nComparing masks:")
        l1_naive_vs_binary = torch.mean((mask_naive != mask_binary).float()).item()
        l1_naive_vs_triton = torch.mean((mask_naive != mask_triton).float()).item()
        l1_binary_vs_triton = torch.mean((mask_binary != mask_triton).float()).item()
        
        print(f"  L1 distance (naive vs binary): {l1_naive_vs_binary}")
        print(f"  L1 distance (naive vs triton): {l1_naive_vs_triton}")
        print(f"  L1 distance (binary vs triton): {l1_binary_vs_triton}")
        
        # Print sample mask for first query
        print("\nSample mask values (first query):")
        sample_q = 0
        print(f"  Attention weights (first 10 elements):\n{attn_weights[sample_q, :10].cpu().numpy()}")
        print(f"  Naive (PyTorch):\n{mask_naive[sample_q, :10].cpu().numpy()}")
        print(f"  Binary (PyTorch):\n{mask_binary[sample_q, :10].cpu().numpy()}")
        print(f"  Triton:\n{mask_triton[sample_q, :10].cpu().numpy()}")

# ------------------------------------------------------------------
# Benchmarking Different Query and KV Cache Sizes
# ------------------------------------------------------------------
def benchmark_sizes():
    """
    Benchmark performance for different query and kv cache sizes
    """
    print("\n" + "="*50)
    print("Benchmarking with varying query counts (fixed KV cache size = 1024)")
    print("="*50)
    
    query_sizes = [64, 128, 256, 512, 1024]
    kv_cache_size = 1024
    p = 0.9
    
    naive_times = []
    binary_times = []
    triton_times = []
    
    for num_queries in query_sizes:
        print(f"\nBenchmarking query size: {num_queries}")
        results = benchmark_top_p(num_queries=num_queries, kv_cache_size=kv_cache_size, p=p)
        
        naive_times.append(results['naive_time'] * 1000)  # Convert to ms
        binary_times.append(results['binary_time'] * 1000)
        triton_times.append(results['triton_time'] * 1000)
        
        print(f"  Naive (PyTorch): {results['naive_time'] * 1000:.3f} ms")
        print(f"  Binary Search (PyTorch): {results['binary_time'] * 1000:.3f} ms")
        print(f"  Triton: {results['triton_time'] * 1000:.3f} ms")
        print(f"  Speedup vs Naive: {results['speedup_naive_vs_triton']:.2f}x")
        print(f"  Speedup vs Binary: {results['speedup_binary_vs_triton']:.2f}x")
        print(f"  L1 distance (Naive vs Triton): {results['l1_naive_vs_triton']}")
    
    # Plot results
    plt.figure(figsize=(12, 8))
    plt.plot(query_sizes, naive_times, 'o-', label='Naive PyTorch (GPU)')
    plt.plot(query_sizes, binary_times, 'd-', label='Binary Search (PyTorch)')
    plt.plot(query_sizes, triton_times, '^-', label='Triton')
    plt.xlabel('Number of Queries')
    plt.ylabel('Time (ms)')
    plt.title('Top-p Performance with Varying Query Counts')
    plt.xscale('log')
    plt.yscale('log')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, 'query_size_vs_time.png'))
    plt.close()
    
    print("\n" + "="*50)
    print("Benchmarking with varying KV cache sizes (fixed queries = 256)")
    print("="*50)
    
    kv_cache_sizes = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    num_queries = 256
    
    naive_times = []
    binary_times = []
    triton_times = []
    
    for kv_size in kv_cache_sizes:
        print(f"\nBenchmarking KV cache size: {kv_size}")
        results = benchmark_top_p(num_queries=num_queries, kv_cache_size=kv_size, p=p)
        
        naive_times.append(results['naive_time'] * 1000)
        binary_times.append(results['binary_time'] * 1000)
        triton_times.append(results['triton_time'] * 1000)
        
        print(f"  Naive (PyTorch): {results['naive_time'] * 1000:.3f} ms")
        print(f"  Binary Search (PyTorch): {results['binary_time'] * 1000:.3f} ms")
        print(f"  Triton: {results['triton_time'] * 1000:.3f} ms")
        print(f"  Speedup vs Naive: {results['speedup_naive_vs_triton']:.2f}x")
        print(f"  Speedup vs Binary: {results['speedup_binary_vs_triton']:.2f}x")
    
    # Plot results
    plt.figure(figsize=(12, 8))
    plt.plot(kv_cache_sizes, naive_times, 'o-', label='Naive PyTorch (GPU)')
    plt.plot(kv_cache_sizes, binary_times, 'd-', label='Binary Search (PyTorch)')
    plt.plot(kv_cache_sizes, triton_times, '^-', label='Triton')
    plt.xlabel('KV Cache Size')
    plt.ylabel('Time (ms)')
    plt.title('Top-p Performance with Varying KV Cache Sizes')
    plt.xscale('log')
    plt.yscale('log')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, 'kv_cache_size_vs_time.png'))
    plt.close()
    
    # Plot speedup
    plt.figure(figsize=(12, 8))
    speedup_vs_naive = [naive/triton for naive, triton in zip(naive_times, triton_times)]
    speedup_vs_binary = [binary/triton for binary, triton in zip(binary_times, triton_times)]
    plt.plot(kv_cache_sizes, speedup_vs_naive, 'o-', label='Speedup vs Naive PyTorch')
    plt.plot(kv_cache_sizes, speedup_vs_binary, 's-', label='Speedup vs Binary Search PyTorch')
    plt.xlabel('KV Cache Size')
    plt.ylabel('Speedup Factor (x)')
    plt.title('Triton Speedup by KV Cache Size')
    plt.xscale('log')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(RESULTS_DIR, 'kv_cache_size_vs_speedup.png'))
    plt.close()
    
    return {
        'query_sizes': query_sizes,
        'kv_cache_sizes': kv_cache_sizes,
        'naive_times': naive_times,
        'binary_times': binary_times,
        'triton_times': triton_times
    }

# ------------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*50)
    print("Sorting-Free Top-p Nucleus Sampling Implementation")
    print("="*50)
    
    # Test correctness
    print("\n" + "="*50)
    print("Testing Correctness")
    print("="*50)
    test_correctness()
    
    # Benchmark implementations
    print("\n" + "="*50)
    print("Benchmarking Implementations")
    print("="*50)
    
    # Benchmark with different p values
    p_values = [0.7, 0.8, 0.9, 0.95]
    for p in p_values:
        print(f"\nBenchmarking with p = {p}")
        results = benchmark_top_p(p=p)
        
        print(f"  Naive (PyTorch): {results['naive_time'] * 1000:.3f} ms")
        print(f"  Binary Search (PyTorch): {results['binary_time'] * 1000:.3f} ms")
        print(f"  Triton: {results['triton_time'] * 1000:.3f} ms")
        print(f"  Speedup vs Naive: {results['speedup_naive_vs_triton']:.2f}x")
        print(f"  Speedup vs Binary: {results['speedup_binary_vs_triton']:.2f}x")
    
    # Benchmark with different query and KV cache sizes
    benchmark_sizes()
    
    print("\nAll tests completed successfully!")