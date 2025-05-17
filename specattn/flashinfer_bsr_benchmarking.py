import torch
import time
import numpy as np
import matplotlib.pyplot as plt
from flashinfer import BlockSparseAttentionWrapper
import cProfile
import pstats
import io
from line_profiler import LineProfiler
import contextlib

# Naive PyTorch implementation for comparison
def naive_attention_impl(query, key, value, attention_mask=None):
    """
    Naive PyTorch implementation of attention with mask.
    
    Args:
        query: [batch_size, seq_len, num_heads, head_dim]
        key: [batch_size, kv_seq_len, num_heads, head_dim]
        value: [batch_size, kv_seq_len, num_heads, head_dim]
        attention_mask: [batch_size, seq_len, kv_seq_len] or [seq_len, kv_seq_len]
        
    Returns:
        attn_output: [batch_size, seq_len, num_heads, head_dim]
    """
    batch_size, seq_len, num_heads, head_dim = query.shape
    _, kv_seq_len, _, _ = key.shape
    
    # Reshape for batch matrix multiplication
    q = query.transpose(1, 2)  # [batch_size, num_heads, seq_len, head_dim]
    k = key.transpose(1, 2)    # [batch_size, num_heads, kv_seq_len, head_dim]
    v = value.transpose(1, 2)  # [batch_size, num_heads, kv_seq_len, head_dim]
    
    # Calculate attention scores
    scale = 1.0 / (head_dim ** 0.5)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [batch_size, num_heads, seq_len, kv_seq_len]
    
    # Apply mask
    if attention_mask is not None:
        if attention_mask.dim() == 2:
            # Mask shape: [seq_len, kv_seq_len]
            expanded_mask = attention_mask.unsqueeze(0).unsqueeze(1)  # [1, 1, seq_len, kv_seq_len]
        else:
            # Mask shape: [batch_size, seq_len, kv_seq_len]
            expanded_mask = attention_mask.unsqueeze(1)  # [batch_size, 1, seq_len, kv_seq_len]
        
        scores = scores.masked_fill(~expanded_mask, float('-inf'))
    
    # Apply softmax
    attn_weights = torch.nn.functional.softmax(scores, dim=-1)
    
    # Calculate attention output
    attn_output = torch.matmul(attn_weights, v)  # [batch_size, num_heads, seq_len, head_dim]
    attn_output = attn_output.transpose(1, 2)    # [batch_size, seq_len, num_heads, head_dim]
    
    return attn_output

# Breaking down flashinfer_attention_impl into smaller components for profiling
def check_inputs(query_states, K_Cache, V_Cache):
    """Check and validate input tensors."""
    assert query_states.dtype == torch.float16, f"query_states must be float16, got {query_states.dtype}"
    assert K_Cache.dtype == torch.float16 and V_Cache.dtype == torch.float16, "KV caches must be float16"

def update_kv_cache(K_Cache, V_Cache, key_states, value_states, batch_idx, offset, L_q):
    """Update KV cache with new key and value states."""
    K_Cache[batch_idx, offset:offset+L_q] = key_states[batch_idx]
    V_Cache[batch_idx, offset:offset+L_q] = value_states[batch_idx]
    
    # Get full KV sequence including both cache and new tokens
    k_full = K_Cache[batch_idx, :offset+L_q]  # [L_k, H, D]
    v_full = V_Cache[batch_idx, :offset+L_q]  # [L_k, H, D]
    
    return k_full, v_full

def build_attention_mask(L_q, L_k, offset, causal, attention_mask, device):
    """Build the complete attention mask combining causal and custom masks."""
    # Token-level mask (causal + optional attention)
    idx_j = torch.arange(L_k, device=device).unsqueeze(0)  # [1, L_k]
    pos_i = torch.arange(L_q, device=device).unsqueeze(1)  # [L_q, 1]
    
    # Apply causal masking
    if causal:
        allow_causal = idx_j <= (offset + pos_i)  # [L_q, L_k]
    else:
        allow_causal = torch.ones((L_q, L_k), dtype=torch.bool, device=device)
    
    # Apply custom attention mask if provided
    if attention_mask is not None:
        # Ensure attention_mask is 2D as required
        assert attention_mask.dim() == 2, "Attention mask must be 2D [seq_len, total_seq_len]"
        custom_mask = attention_mask.to(torch.bool)
        allow = allow_causal & custom_mask
    else:
        allow = allow_causal
    
    return allow

def create_sparse_indices(allow_mask, device):
    """Create CSR-style indices for block sparse attention."""
    L_q = allow_mask.size(0)
    
    # CSR-style indices for block size 1×1
    indptr = [0]
    indices = []
    for i in range(L_q):
        cols = torch.nonzero(allow_mask[i], as_tuple=True)[0].tolist()
        indices.extend(cols)
        indptr.append(len(indices))
    
    indptr_tensor = torch.tensor(indptr, dtype=torch.int32, device=device)
    indices_tensor = torch.tensor(indices, dtype=torch.int32, device=device)
    
    return indptr_tensor, indices_tensor

def run_sparse_attention(bsr, query, k_full, v_full, indptr, indices, L_q, L_k, num_heads, head_dim, workspace):
    """Run the block sparse attention operation."""
    # Plan and run sparse attention
    bsr.plan(
        indptr,
        indices,
        M=L_q,
        N=L_k,
        R=1,
        C=1,
        num_qo_heads=num_heads,
        num_kv_heads=num_heads,
        head_dim=head_dim
    )
    
    # Run attention operation
    out_run = bsr.run(query, k_full, v_full)  # [L_q, H, D]
    
    return out_run

def flashinfer_attention_impl(query_states, K_Cache, V_Cache, key_states, value_states, 
                            causal=True, cache_seqlens=None, attention_mask=None,
                            workspace_size=128 * 1024 * 1024):
    """
    An implementation of flash attention with KV cache using FlashInfer's sparse attention.
    
    Args:
        query_states: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
        K_Cache: Cached keys from previous tokens [batch_size, cache_max_len, num_heads, head_dim]
        V_Cache: Cached values from previous tokens [batch_size, cache_max_len, num_heads, head_dim]
        key_states: New key states for current tokens [batch_size, seq_len, num_heads, head_dim]
        value_states: New value states for current tokens [batch_size, seq_len, num_heads, head_dim]
        causal: Whether to apply causal masking (default: True)
        cache_seqlens: Length of valid cache entries for each batch [batch_size]
        attention_mask: Optional custom attention mask [batch_size, seq_len, total_seq_len] or [seq_len, total_seq_len]
        workspace_size: Size of workspace buffer for FlashInfer (default: 128MB)
        
    Returns:
        attn_output: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
    """
    # Enforce float16 inputs for FlashInfer
    check_inputs(query_states, K_Cache, V_Cache)
    
    B, L_q, H, D = query_states.shape
    device = query_states.device
    
    # Initialize cache_seqlens if not provided
    if cache_seqlens is None:
        cache_seqlens = [K_Cache.size(1)] * B
    
    outputs = []
    
    for b in range(B):
        off = cache_seqlens[b]
        
        # Update KV cache and get full sequence
        k_full, v_full = update_kv_cache(K_Cache, V_Cache, key_states, value_states, b, off, L_q)
        
        L_k = k_full.size(0)
        
        # Build attention mask
        allow = build_attention_mask(L_q, L_k, off, causal, attention_mask, device)
        
        # Create CSR-style indices for block size 1×1
        indptr_tensor, indices_tensor = create_sparse_indices(allow, device)
        
        # Create workspace and BlockSparseAttentionWrapper
        workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
        bsr = BlockSparseAttentionWrapper(workspace)
        
        # Run attention operation
        out_run = run_sparse_attention(
            bsr, query_states[b], k_full, v_full, 
            indptr_tensor, indices_tensor, 
            L_q, L_k, H, D, workspace
        )
        
        outputs.append(out_run)
    
    # Stack outputs along batch dimension
    return torch.stack(outputs, dim=0)

def create_attention_mask(num_queries, cache_seq_len, sparsity=0.5, random_seed=42):
    """
    Create a random attention mask with the specified sparsity.
    
    Args:
        num_queries: Number of query tokens
        cache_seq_len: Length of the cache sequence
        sparsity: Fraction of connections to mask out (0.0 = dense, 1.0 = fully masked)
        random_seed: Seed for reproducibility
        
    Returns:
        mask: Boolean tensor of shape [num_queries, num_queries + cache_seq_len]
    """
    total_seq_len = num_queries + cache_seq_len
    
    # Set random seed for reproducibility
    np.random.seed(random_seed)
    
    # Create a random boolean mask
    rand_values = np.random.rand(num_queries, total_seq_len)
    mask = torch.tensor(rand_values >= sparsity, dtype=torch.bool)
    
    return mask

# Profiling functions
def profile_func_with_cprofile(func, *args, **kwargs):
    """Profile a function using cProfile."""
    pr = cProfile.Profile()
    pr.enable()
    result = func(*args, **kwargs)
    pr.disable()
    
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
    ps.print_stats(20)  # Print top 20 functions
    print(s.getvalue())
    
    return result

def profile_line_by_line(func):
    """
    Create a line profiler decorator that can be applied to functions
    to profile them line by line.
    """
    def wrapper(*args, **kwargs):
        profiler = LineProfiler()
        profiled_func = profiler(func)
        result = profiled_func(*args, **kwargs)
        profiler.print_stats()
        return result
    return wrapper

# Apply line profiler decorators to the component functions
check_inputs = profile_line_by_line(check_inputs)
update_kv_cache = profile_line_by_line(update_kv_cache)
build_attention_mask = profile_line_by_line(build_attention_mask)
create_sparse_indices = profile_line_by_line(create_sparse_indices)
run_sparse_attention = profile_line_by_line(run_sparse_attention)

def profiled_flashinfer_attention_impl(*args, **kwargs):
    """A wrapper function that profiles the flashinfer_attention_impl function."""
    print("\n" + "=" * 50)
    print("PROFILING flashinfer_attention_impl")
    print("=" * 50)
    
    return profile_func_with_cprofile(flashinfer_attention_impl, *args, **kwargs)

def detailed_profile_flashinfer_components(
    batch_size=1,
    num_heads=16,
    head_dim=64,
    num_queries=64,
    cache_seq_len=1024,
    sparsity=0.5,
    causal=True,
    device="cuda"
):
    """Run a detailed profiling of each component of flashinfer_attention_impl."""
    print("\n" + "=" * 50)
    print("DETAILED COMPONENT PROFILING")
    print("=" * 50)
    
    # Create test inputs
    torch.manual_seed(42)
    query = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
    key = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
    value = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
    
    # Create KV cache
    kv_cache_size = cache_seq_len + num_queries  # Total size including room for new tokens
    K_Cache = torch.randn(batch_size, kv_cache_size, num_heads, head_dim, dtype=torch.float16, device=device)
    V_Cache = torch.randn(batch_size, kv_cache_size, num_heads, head_dim, dtype=torch.float16, device=device)
    
    # Create attention mask
    attention_mask = create_attention_mask(num_queries, cache_seq_len, sparsity=sparsity).to(device)
    
    # Initialize parameters
    off = cache_seq_len
    b = 0  # Batch index (since batch_size is 1)
    
    # Profile each component separately
    print("\nProfiling check_inputs:")
    check_inputs(query, K_Cache, V_Cache)
    
    print("\nProfiling update_kv_cache:")
    k_full, v_full = update_kv_cache(K_Cache.clone(), V_Cache.clone(), key, value, b, off, num_queries)
    
    L_k = k_full.size(0)
    
    print("\nProfiling build_attention_mask:")
    allow = build_attention_mask(num_queries, L_k, off, causal, attention_mask, device)
    
    print("\nProfiling create_sparse_indices:")
    indptr_tensor, indices_tensor = create_sparse_indices(allow, device)
    
    # Create workspace for BlockSparseAttentionWrapper
    workspace_size = 128 * 1024 * 1024
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
    bsr = BlockSparseAttentionWrapper(workspace)
    
    print("\nProfiling run_sparse_attention:")
    _ = run_sparse_attention(
        bsr, query[b], k_full, v_full, 
        indptr_tensor, indices_tensor, 
        num_queries, L_k, num_heads, head_dim, workspace
    )
    
    # Now run the full function with cProfile
    print("\nProfiling the full flashinfer_attention_impl function:")
    _ = profiled_flashinfer_attention_impl(
        query, K_Cache.clone(), V_Cache.clone(), key, value,
        causal=causal, cache_seqlens=[cache_seq_len], 
        attention_mask=attention_mask
    )

def benchmark_attention_implementations(
    batch_size=1,
    num_heads=16,
    head_dim=64,
    num_queries=64,
    cache_seq_len=1024,
    sparsity=0.5,
    causal=True,
    num_runs=10,
    device="cuda",
    profile_mode=False
):
    """
    Benchmark FlashInfer vs. naive PyTorch attention implementations.
    
    Args:
        batch_size: Batch size (fixed to 1 for this benchmark)
        num_heads: Number of attention heads
        head_dim: Dimension of each attention head
        num_queries: Number of query tokens
        cache_seq_len: Length of the cache sequence
        sparsity: Fraction of connections to mask out
        causal: Whether to apply causal masking
        num_runs: Number of runs for timing
        device: Device to run on ("cuda" or "cpu")
        profile_mode: Whether to run in profiling mode
        
    Returns:
        times_flashinfer: List of execution times for FlashInfer
        times_torch: List of execution times for naive PyTorch
        is_correct: Whether the results match within tolerance
    """
    assert batch_size == 1, "Batch size must be 1 for this benchmark"
    
    # Create random inputs
    torch.manual_seed(42)
    query = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
    key = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
    value = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
    
    # Create KV cache
    kv_cache_size = cache_seq_len + num_queries  # Total size including room for new tokens
    K_Cache = torch.randn(batch_size, kv_cache_size, num_heads, head_dim, dtype=torch.float16, device=device)
    V_Cache = torch.randn(batch_size, kv_cache_size, num_heads, head_dim, dtype=torch.float16, device=device)
    
    # Create attention mask [num_queries, num_queries + cache_seq_len]
    attention_mask = create_attention_mask(num_queries, cache_seq_len, sparsity=sparsity).to(device)
    
    # Reference calculation with naive PyTorch
    K_Cache_copy = K_Cache.clone()
    V_Cache_copy = V_Cache.clone()
    
    # Update KV cache
    off = cache_seq_len
    K_Cache_copy[0, off:off+num_queries] = key[0]
    V_Cache_copy[0, off:off+num_queries] = value[0]
    
    # Get full KV sequence
    k_full = K_Cache_copy[0, :off+num_queries]  # [L_k, H, D]
    v_full = V_Cache_copy[0, :off+num_queries]  # [L_k, H, D]
    
    # Reshape for naive attention
    k_full_expanded = k_full.unsqueeze(0)  # [1, L_k, H, D]
    v_full_expanded = v_full.unsqueeze(0)  # [1, L_k, H, D]
    
    # If in profile mode, run detailed profiling
    if profile_mode:
        detailed_profile_flashinfer_components(
            batch_size=batch_size,
            num_heads=num_heads,
            head_dim=head_dim,
            num_queries=num_queries,
            cache_seq_len=cache_seq_len,
            sparsity=sparsity,
            causal=causal,
            device=device
        )
        return [], [], True
    
    # Time FlashInfer implementation
    times_flashinfer = []
    
    # Warm-up run
    _ = flashinfer_attention_impl(
        query, K_Cache.clone(), V_Cache.clone(), key, value,
        causal=causal, cache_seqlens=[cache_seq_len], 
        attention_mask=attention_mask
    )
    
    torch.cuda.synchronize()
    
    for _ in range(num_runs):
        K_Cache_run = K_Cache.clone()
        V_Cache_run = V_Cache.clone()
        
        torch.cuda.synchronize()
        start = time.time()
        
        out_flashinfer = flashinfer_attention_impl(
            query, K_Cache_run, V_Cache_run, key, value,
            causal=causal, cache_seqlens=[cache_seq_len], 
            attention_mask=attention_mask
        )
        
        torch.cuda.synchronize()
        end = time.time()
        times_flashinfer.append((end - start) * 1000)  # ms
    
    # Time naive PyTorch implementation
    times_torch = []
    
    # Apply causal mask if needed
    if causal:
        total_seq_len = num_queries + cache_seq_len
        idx_j = torch.arange(total_seq_len, device=device).unsqueeze(0)  # [1, L_k]
        pos_i = torch.arange(num_queries, device=device).unsqueeze(1)  # [L_q, 1]
        causal_mask = idx_j <= (cache_seq_len + pos_i)  # [L_q, L_k]
        combined_mask = causal_mask & attention_mask
    else:
        combined_mask = attention_mask
    
    # Warm-up run
    _ = naive_attention_impl(query, k_full_expanded, v_full_expanded, combined_mask)
    
    torch.cuda.synchronize()
    
    for _ in range(num_runs):
        torch.cuda.synchronize()
        start = time.time()
        
        out_torch = naive_attention_impl(query, k_full_expanded, v_full_expanded, combined_mask)
        
        torch.cuda.synchronize()
        end = time.time()
        times_torch.append((end - start) * 1000)  # ms
    
    # Check correctness
    abs_diff = torch.abs(out_flashinfer - out_torch).max().item()
    rel_diff = abs_diff / (torch.abs(out_torch).max().item() + 1e-6)
    is_correct = rel_diff < 1e-3  # Allow for small floating-point differences
    
    print(f"Max absolute difference: {abs_diff:.6f}")
    print(f"Max relative difference: {rel_diff:.6f}")
    print(f"Results match within tolerance: {is_correct}")
    
    return times_flashinfer, times_torch, is_correct

def plot_benchmarks(config_list, flashinfer_times, torch_times, metric='num_queries', title=None):
    """
    Plot benchmark results comparing FlashInfer and PyTorch implementations.
    
    Args:
        config_list: List of configuration values (x-axis)
        flashinfer_times: List of FlashInfer execution times
        torch_times: List of PyTorch execution times
        metric: Name of the configuration parameter being varied
        title: Optional title override
    """
    plt.figure(figsize=(10, 6))
    plt.plot(config_list, flashinfer_times, 'o-', label='FlashInfer')
    plt.plot(config_list, torch_times, 's-', label='PyTorch')
    
    plt.xlabel(metric.replace('_', ' ').title())
    plt.ylabel('Execution Time (ms)')
    plt.title(title or f'Attention Performance: FlashInfer vs. PyTorch ({metric})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Add speedup text
    for i, (x, y1, y2) in enumerate(zip(config_list, flashinfer_times, torch_times)):
        speedup = y2 / y1
        plt.annotate(f'{speedup:.1f}x', 
                    xy=(x, (y1 + y2) / 2), 
                    xytext=(5, 0), 
                    textcoords='offset points',
                    fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f'attention_benchmark_{metric}.png')
    plt.close()

def run_profile_benchmarks():
    """Run detailed profiling on FlashInfer attention implementation."""
    print("Running detailed profiling...")
    
    # Common parameters for profiling
    profile_params = {
        'batch_size': 1,
        'num_heads': 16,
        'head_dim': 64,
        'num_queries': 64,
        'cache_seq_len': 1024,
        'sparsity': 0.5,
        'causal': True,
        'num_runs': 1,
        'profile_mode': True
    }
    
    # Run profiling
    benchmark_attention_implementations(**profile_params)
    
    print("\nDetailed profiling completed!")

def run_various_benchmarks():
    """Run benchmarks with different configurations and plot results."""
    print("Running benchmark suite...")
    
    # Common parameters
    base_params = {
        'batch_size': 1,
        'num_heads': 16,
        'head_dim': 64,
        'num_queries': 64,
        'cache_seq_len': 1024,
        'sparsity': 0.5,
        'causal': True,
        'num_runs': 5
    }
    
    # 1. Vary number of queries
    query_sizes = [16, 32, 64, 128, 256]
    flashinfer_times_q = []
    torch_times_q = []
    
    print("\nBenchmark 1: Varying number of queries")
    for q in query_sizes:
        print(f"\nTesting with {q} queries...")
        params = base_params.copy()
        params['num_queries'] = q
        fi_times, torch_times, correct = benchmark_attention_implementations(**params)
        flashinfer_times_q.append(np.mean(fi_times))
        torch_times_q.append(np.mean(torch_times))
    
    plot_benchmarks(query_sizes, flashinfer_times_q, torch_times_q, 'num_queries')
    
    # 2. Vary cache sequence length
    cache_lengths = [256, 512, 1024, 2048, 4096]
    flashinfer_times_c = []
    torch_times_c = []
    
    print("\nBenchmark 2: Varying cache sequence length")
    for c in cache_lengths:
        print(f"\nTesting with cache length {c}...")
        params = base_params.copy()
        params['cache_seq_len'] = c
        fi_times, torch_times, correct = benchmark_attention_implementations(**params)
        flashinfer_times_c.append(np.mean(fi_times))
        torch_times_c.append(np.mean(torch_times))
    
    plot_benchmarks(cache_lengths, flashinfer_times_c, torch_times_c, 'cache_seq_len')
    
    # 3. Vary sparsity level
    sparsity_levels = [0.0, 0.25, 0.5, 0.75, 0.9]
    flashinfer_times_s = []
    torch_times_s = []
    
    print("\nBenchmark 3: Varying sparsity level")
    for s in sparsity_levels:
        print(f"\nTesting with sparsity {s:.2f}...")
        params = base_params.copy()
        params['sparsity'] = s
        fi_times, torch_times, correct = benchmark_attention_implementations(**params)
        flashinfer_times_s.append(np.mean(fi_times))
        torch_times_s.append(np.mean(torch_times))
    
    plot_benchmarks(sparsity_levels, flashinfer_times_s, torch_times_s, 'sparsity')
    
    # 4. Vary number of heads
    head_counts = [8, 16, 32, 64]
    flashinfer_times_h = []
    torch_times_h = []
    
    print("\nBenchmark 4: Varying number of attention heads")
    for h in head_counts:
        print(f"\nTesting with {h} heads...")
        params = base_params.copy()
        params['num_heads'] = h
        fi_times, torch_times, correct = benchmark_attention_implementations(**params)
        flashinfer_times_h.append(np.mean(fi_times))
        torch_times_h.append(np.mean(torch_times))
    
    plot_benchmarks(head_counts, flashinfer_times_h, torch_times_h, 'num_heads')
    
    print("\nAll benchmarks completed!")

if __name__ == "__main__":
    # First run detailed profiling
    run_profile_benchmarks()
    
    # Single benchmark with detailed results
    print("\nRunning detailed benchmark with default parameters...")
    fi_times, torch_times, correct = benchmark_attention_implementations()
    
    print(f"\nFlashInfer average time: {np.mean(fi_times):.3f} ms (std: {np.std(fi_times):.3f})")
    print(f"PyTorch average time: {np.mean(torch_times):.3f} ms (std: {np.std(torch_times):.3f})")
    print(f"Speedup: {np.mean(torch_times) / np.mean(fi_times):.2f}x")
    
    # Run benchmarks with various parameters
    run_various_benchmarks()