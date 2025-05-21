# import torch
# import time
# import numpy as np
# import matplotlib.pyplot as plt
# from flashinfer import BlockSparseAttentionWrapper
# import cProfile
# import pstats
# import io
# from line_profiler import LineProfiler
# import contextlib

# # Naive PyTorch implementation for comparison
# def naive_attention_impl(query, key, value, attention_mask=None):
#     """
#     Naive PyTorch implementation of attention with mask.
    
#     Args:
#         query: [batch_size, seq_len, num_heads, head_dim]
#         key: [batch_size, kv_seq_len, num_heads, head_dim]
#         value: [batch_size, kv_seq_len, num_heads, head_dim]
#         attention_mask: [batch_size, seq_len, kv_seq_len] or [seq_len, kv_seq_len]
        
#     Returns:
#         attn_output: [batch_size, seq_len, num_heads, head_dim]
#     """
#     batch_size, seq_len, num_heads, head_dim = query.shape
#     _, kv_seq_len, _, _ = key.shape
    
#     # Reshape for batch matrix multiplication
#     q = query.transpose(1, 2)  # [batch_size, num_heads, seq_len, head_dim]
#     k = key.transpose(1, 2)    # [batch_size, num_heads, kv_seq_len, head_dim]
#     v = value.transpose(1, 2)  # [batch_size, num_heads, kv_seq_len, head_dim]
    
#     # Calculate attention scores
#     scale = 1.0 / (head_dim ** 0.5)
#     scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [batch_size, num_heads, seq_len, kv_seq_len]
    
#     # Apply mask
#     if attention_mask is not None:
#         if attention_mask.dim() == 2:
#             # Mask shape: [seq_len, kv_seq_len]
#             expanded_mask = attention_mask.unsqueeze(0).unsqueeze(1)  # [1, 1, seq_len, kv_seq_len]
#         else:
#             # Mask shape: [batch_size, seq_len, kv_seq_len]
#             expanded_mask = attention_mask.unsqueeze(1)  # [batch_size, 1, seq_len, kv_seq_len]
        
#         scores = scores.masked_fill(~expanded_mask, float('-inf'))
    
#     # Apply softmax
#     attn_weights = torch.nn.functional.softmax(scores, dim=-1)
    
#     # Calculate attention output
#     attn_output = torch.matmul(attn_weights, v)  # [batch_size, num_heads, seq_len, head_dim]
#     attn_output = attn_output.transpose(1, 2)    # [batch_size, seq_len, num_heads, head_dim]
    
#     return attn_output

# # Breaking down flashinfer_attention_impl into smaller components for profiling
# def check_inputs(query_states, K_Cache, V_Cache):
#     """Check and validate input tensors."""
#     assert query_states.dtype == torch.float16, f"query_states must be float16, got {query_states.dtype}"
#     assert K_Cache.dtype == torch.float16 and V_Cache.dtype == torch.float16, "KV caches must be float16"

# def update_kv_cache(K_Cache, V_Cache, key_states, value_states, batch_idx, offset, L_q):
#     """Update KV cache with new key and value states."""
#     K_Cache[batch_idx, offset:offset+L_q] = key_states[batch_idx]
#     V_Cache[batch_idx, offset:offset+L_q] = value_states[batch_idx]
    
#     # Get full KV sequence including both cache and new tokens
#     k_full = K_Cache[batch_idx, :offset+L_q]  # [L_k, H, D]
#     v_full = V_Cache[batch_idx, :offset+L_q]  # [L_k, H, D]
    
#     return k_full, v_full

# def build_attention_mask(L_q, L_k, offset, causal, attention_mask, device):
#     """Build the complete attention mask combining causal and custom masks."""
#     # Token-level mask (causal + optional attention)
#     idx_j = torch.arange(L_k, device=device).unsqueeze(0)  # [1, L_k]
#     pos_i = torch.arange(L_q, device=device).unsqueeze(1)  # [L_q, 1]
    
#     # Apply causal masking
#     if causal:
#         allow_causal = idx_j <= (offset + pos_i)  # [L_q, L_k]
#     else:
#         allow_causal = torch.ones((L_q, L_k), dtype=torch.bool, device=device)
    
#     # Apply custom attention mask if provided
#     if attention_mask is not None:
#         # Ensure attention_mask is 2D as required
#         assert attention_mask.dim() == 2, "Attention mask must be 2D [seq_len, total_seq_len]"
#         custom_mask = attention_mask.to(torch.bool)
#         allow = allow_causal & custom_mask
#     else:
#         allow = allow_causal
    
#     return allow

# def create_sparse_indices(allow_mask, device):
#     """Create CSR-style indices for block sparse attention."""
#     L_q = allow_mask.size(0)
    
#     # CSR-style indices for block size 1×1
#     indptr = [0]
#     indices = []
#     for i in range(L_q):
#         cols = torch.nonzero(allow_mask[i], as_tuple=True)[0].tolist()
#         indices.extend(cols)
#         indptr.append(len(indices))
    
#     indptr_tensor = torch.tensor(indptr, dtype=torch.int32, device=device)
#     indices_tensor = torch.tensor(indices, dtype=torch.int32, device=device)
    
#     return indptr_tensor, indices_tensor

# def run_sparse_attention(bsr, query, k_full, v_full, indptr, indices, L_q, L_k, num_heads, head_dim, workspace):
#     """Run the block sparse attention operation."""
#     # Plan and run sparse attention
#     bsr.plan(
#         indptr,
#         indices,
#         M=L_q,
#         N=L_k,
#         R=1,
#         C=1,
#         num_qo_heads=num_heads,
#         num_kv_heads=num_heads,
#         head_dim=head_dim
#     )
    
#     # Run attention operation
#     out_run = bsr.run(query, k_full, v_full)  # [L_q, H, D]
    
#     return out_run

# def flashinfer_attention_impl(query_states, K_Cache, V_Cache, key_states, value_states, 
#                             causal=False, cache_seqlens=None, attention_mask=None,
#                             workspace_size=128 * 1024 * 1024):
#     """
#     An implementation of flash attention with KV cache using FlashInfer's sparse attention.
    
#     Args:
#         query_states: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
#         K_Cache: Cached keys from previous tokens [batch_size, cache_max_len, num_heads, head_dim]
#         V_Cache: Cached values from previous tokens [batch_size, cache_max_len, num_heads, head_dim]
#         key_states: New key states for current tokens [batch_size, seq_len, num_heads, head_dim]
#         value_states: New value states for current tokens [batch_size, seq_len, num_heads, head_dim]
#         causal: Whether to apply causal masking (default: True)
#         cache_seqlens: Length of valid cache entries for each batch [batch_size]
#         attention_mask: Optional custom attention mask [batch_size, seq_len, total_seq_len] or [seq_len, total_seq_len]
#         workspace_size: Size of workspace buffer for FlashInfer (default: 128MB)
        
#     Returns:
#         attn_output: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
#     """
#     # Enforce float16 inputs for FlashInfer
#     check_inputs(query_states, K_Cache, V_Cache)
    
#     B, L_q, H, D = query_states.shape
#     device = query_states.device
    
#     # Initialize cache_seqlens if not provided
#     if cache_seqlens is None:
#         cache_seqlens = [K_Cache.size(1)] * B
    
#     outputs = []
    
#     for b in range(B):
#         off = cache_seqlens[b]
        
#         # Update KV cache and get full sequence
#         k_full, v_full = update_kv_cache(K_Cache, V_Cache, key_states, value_states, b, off, L_q)
        
#         L_k = k_full.size(0)
        
#         # Build attention mask
#         allow = build_attention_mask(L_q, L_k, off, causal, attention_mask, device)
        
#         # Create CSR-style indices for block size 1×1
#         indptr_tensor, indices_tensor = create_sparse_indices(allow, device)
        
#         # Create workspace and BlockSparseAttentionWrapper
#         workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
#         bsr = BlockSparseAttentionWrapper(workspace)
        
#         # Run attention operation
#         out_run = run_sparse_attention(
#             bsr, query_states[b], k_full, v_full, 
#             indptr_tensor, indices_tensor, 
#             L_q, L_k, H, D, workspace
#         )
        
#         outputs.append(out_run)
    
#     # Stack outputs along batch dimension
#     return torch.stack(outputs, dim=0)

# def create_attention_mask(num_queries, cache_seq_len, sparsity=0.5, random_seed=42):
#     """
#     Create a random attention mask with the specified sparsity.
    
#     Args:
#         num_queries: Number of query tokens
#         cache_seq_len: Length of the cache sequence
#         sparsity: Fraction of connections to mask out (0.0 = dense, 1.0 = fully masked)
#         random_seed: Seed for reproducibility
        
#     Returns:
#         mask: Boolean tensor of shape [num_queries, num_queries + cache_seq_len]
#     """
#     total_seq_len = num_queries + cache_seq_len
    
#     # Set random seed for reproducibility
#     np.random.seed(random_seed)
    
#     # Create a random boolean mask
#     rand_values = np.random.rand(num_queries, total_seq_len)
#     mask = torch.tensor(rand_values >= sparsity, dtype=torch.bool)
    
#     return mask

# # Profiling functions
# def profile_func_with_cprofile(func, *args, **kwargs):
#     """Profile a function using cProfile."""
#     pr = cProfile.Profile()
#     pr.enable()
#     result = func(*args, **kwargs)
#     pr.disable()
    
#     s = io.StringIO()
#     ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
#     ps.print_stats(20)  # Print top 20 functions
#     print(s.getvalue())
    
#     return result

# def profile_line_by_line(func):
#     """
#     Create a line profiler decorator that can be applied to functions
#     to profile them line by line.
#     """
#     def wrapper(*args, **kwargs):
#         profiler = LineProfiler()
#         profiled_func = profiler(func)
#         result = profiled_func(*args, **kwargs)
#         profiler.print_stats()
#         return result
#     return wrapper

# # Apply line profiler decorators to the component functions
# check_inputs = profile_line_by_line(check_inputs)
# update_kv_cache = profile_line_by_line(update_kv_cache)
# build_attention_mask = profile_line_by_line(build_attention_mask)
# create_sparse_indices = profile_line_by_line(create_sparse_indices)
# run_sparse_attention = profile_line_by_line(run_sparse_attention)

# def profiled_flashinfer_attention_impl(*args, **kwargs):
#     """A wrapper function that profiles the flashinfer_attention_impl function."""
#     print("\n" + "=" * 50)
#     print("PROFILING flashinfer_attention_impl")
#     print("=" * 50)
    
#     return profile_func_with_cprofile(flashinfer_attention_impl, *args, **kwargs)

# def detailed_profile_flashinfer_components(
#     batch_size=1,
#     num_heads=16,
#     head_dim=64,
#     num_queries=64,
#     cache_seq_len=1024,
#     sparsity=0.5,
#     causal=True,
#     device="cuda"
# ):
#     """Run a detailed profiling of each component of flashinfer_attention_impl."""
#     print("\n" + "=" * 50)
#     print("DETAILED COMPONENT PROFILING")
#     print("=" * 50)
    
#     # Create test inputs
#     torch.manual_seed(42)
#     query = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
#     key = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
#     value = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
    
#     # Create KV cache
#     kv_cache_size = cache_seq_len + num_queries  # Total size including room for new tokens
#     K_Cache = torch.randn(batch_size, kv_cache_size, num_heads, head_dim, dtype=torch.float16, device=device)
#     V_Cache = torch.randn(batch_size, kv_cache_size, num_heads, head_dim, dtype=torch.float16, device=device)
    
#     # Create attention mask
#     attention_mask = create_attention_mask(num_queries, cache_seq_len, sparsity=sparsity).to(device)
    
#     # Initialize parameters
#     off = cache_seq_len
#     b = 0  # Batch index (since batch_size is 1)
    
#     # Profile each component separately
#     print("\nProfiling check_inputs:")
#     check_inputs(query, K_Cache, V_Cache)
    
#     print("\nProfiling update_kv_cache:")
#     k_full, v_full = update_kv_cache(K_Cache.clone(), V_Cache.clone(), key, value, b, off, num_queries)
    
#     L_k = k_full.size(0)
    
#     print("\nProfiling build_attention_mask:")
#     allow = build_attention_mask(num_queries, L_k, off, causal, attention_mask, device)
    
#     print("\nProfiling create_sparse_indices:")
#     indptr_tensor, indices_tensor = create_sparse_indices(allow, device)
    
#     # Create workspace for BlockSparseAttentionWrapper
#     workspace_size = 128 * 1024 * 1024
#     workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
#     bsr = BlockSparseAttentionWrapper(workspace)
    
#     print("\nProfiling run_sparse_attention:")
#     _ = run_sparse_attention(
#         bsr, query[b], k_full, v_full, 
#         indptr_tensor, indices_tensor, 
#         num_queries, L_k, num_heads, head_dim, workspace
#     )
    
#     # Now run the full function with cProfile
#     print("\nProfiling the full flashinfer_attention_impl function:")
#     _ = profiled_flashinfer_attention_impl(
#         query, K_Cache.clone(), V_Cache.clone(), key, value,
#         causal=causal, cache_seqlens=[cache_seq_len], 
#         attention_mask=attention_mask
#     )

# def benchmark_attention_implementations(
#     batch_size=1,
#     num_heads=16,
#     head_dim=64,
#     num_queries=64,
#     cache_seq_len=1024,
#     sparsity=0.5,
#     causal=True,
#     num_runs=10,
#     device="cuda",
#     profile_mode=False
# ):
#     """
#     Benchmark FlashInfer vs. naive PyTorch attention implementations.
    
#     Args:
#         batch_size: Batch size (fixed to 1 for this benchmark)
#         num_heads: Number of attention heads
#         head_dim: Dimension of each attention head
#         num_queries: Number of query tokens
#         cache_seq_len: Length of the cache sequence
#         sparsity: Fraction of connections to mask out
#         causal: Whether to apply causal masking
#         num_runs: Number of runs for timing
#         device: Device to run on ("cuda" or "cpu")
#         profile_mode: Whether to run in profiling mode
        
#     Returns:
#         times_flashinfer: List of execution times for FlashInfer
#         times_torch: List of execution times for naive PyTorch
#         is_correct: Whether the results match within tolerance
#     """
#     assert batch_size == 1, "Batch size must be 1 for this benchmark"
    
#     # Create random inputs
#     torch.manual_seed(42)
#     query = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
#     key = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
#     value = torch.randn(batch_size, num_queries, num_heads, head_dim, dtype=torch.float16, device=device)
    
#     # Create KV cache
#     kv_cache_size = cache_seq_len + num_queries  # Total size including room for new tokens
#     K_Cache = torch.randn(batch_size, kv_cache_size, num_heads, head_dim, dtype=torch.float16, device=device)
#     V_Cache = torch.randn(batch_size, kv_cache_size, num_heads, head_dim, dtype=torch.float16, device=device)
    
#     # Create attention mask [num_queries, num_queries + cache_seq_len]
#     attention_mask = create_attention_mask(num_queries, cache_seq_len, sparsity=sparsity).to(device)
    
#     # Reference calculation with naive PyTorch
#     K_Cache_copy = K_Cache.clone()
#     V_Cache_copy = V_Cache.clone()
    
#     # Update KV cache
#     off = cache_seq_len
#     K_Cache_copy[0, off:off+num_queries] = key[0]
#     V_Cache_copy[0, off:off+num_queries] = value[0]
    
#     # Get full KV sequence
#     k_full = K_Cache_copy[0, :off+num_queries]  # [L_k, H, D]
#     v_full = V_Cache_copy[0, :off+num_queries]  # [L_k, H, D]
    
#     # Reshape for naive attention
#     k_full_expanded = k_full.unsqueeze(0)  # [1, L_k, H, D]
#     v_full_expanded = v_full.unsqueeze(0)  # [1, L_k, H, D]
    
#     # If in profile mode, run detailed profiling
#     if profile_mode:
#         detailed_profile_flashinfer_components(
#             batch_size=batch_size,
#             num_heads=num_heads,
#             head_dim=head_dim,
#             num_queries=num_queries,
#             cache_seq_len=cache_seq_len,
#             sparsity=sparsity,
#             causal=causal,
#             device=device
#         )
#         return [], [], True
    
#     # Time FlashInfer implementation
#     times_flashinfer = []
    
#     # Warm-up run
#     _ = flashinfer_attention_impl(
#         query, K_Cache.clone(), V_Cache.clone(), key, value,
#         causal=causal, cache_seqlens=[cache_seq_len], 
#         attention_mask=attention_mask
#     )
    
#     torch.cuda.synchronize()
    
#     for _ in range(num_runs):
#         K_Cache_run = K_Cache.clone()
#         V_Cache_run = V_Cache.clone()
        
#         torch.cuda.synchronize()
#         start = time.time()
        
#         out_flashinfer = flashinfer_attention_impl(
#             query, K_Cache_run, V_Cache_run, key, value,
#             causal=causal, cache_seqlens=[cache_seq_len], 
#             attention_mask=attention_mask
#         )
        
#         torch.cuda.synchronize()
#         end = time.time()
#         times_flashinfer.append((end - start) * 1000)  # ms
    
#     # Time naive PyTorch implementation
#     times_torch = []
    
#     # Apply causal mask if needed
#     if causal:
#         total_seq_len = num_queries + cache_seq_len
#         idx_j = torch.arange(total_seq_len, device=device).unsqueeze(0)  # [1, L_k]
#         pos_i = torch.arange(num_queries, device=device).unsqueeze(1)  # [L_q, 1]
#         causal_mask = idx_j <= (cache_seq_len + pos_i)  # [L_q, L_k]
#         combined_mask = causal_mask & attention_mask
#     else:
#         combined_mask = attention_mask
    
#     # Warm-up run
#     _ = naive_attention_impl(query, k_full_expanded, v_full_expanded, combined_mask)
    
#     torch.cuda.synchronize()
    
#     for _ in range(num_runs):
#         torch.cuda.synchronize()
#         start = time.time()
        
#         out_torch = naive_attention_impl(query, k_full_expanded, v_full_expanded, combined_mask)
        
#         torch.cuda.synchronize()
#         end = time.time()
#         times_torch.append((end - start) * 1000)  # ms
    
#     # Check correctness
#     abs_diff = torch.abs(out_flashinfer - out_torch).max().item()
#     rel_diff = abs_diff / (torch.abs(out_torch).max().item() + 1e-6)
#     is_correct = rel_diff < 1e-3  # Allow for small floating-point differences
    
#     print(f"Max absolute difference: {abs_diff:.6f}")
#     print(f"Max relative difference: {rel_diff:.6f}")
#     print(f"Results match within tolerance: {is_correct}")
    
#     return times_flashinfer, times_torch, is_correct

# def plot_benchmarks(config_list, flashinfer_times, torch_times, metric='num_queries', title=None):
#     """
#     Plot benchmark results comparing FlashInfer and PyTorch implementations.
    
#     Args:
#         config_list: List of configuration values (x-axis)
#         flashinfer_times: List of FlashInfer execution times
#         torch_times: List of PyTorch execution times
#         metric: Name of the configuration parameter being varied
#         title: Optional title override
#     """
#     plt.figure(figsize=(10, 6))
#     plt.plot(config_list, flashinfer_times, 'o-', label='FlashInfer')
#     plt.plot(config_list, torch_times, 's-', label='PyTorch')
    
#     plt.xlabel(metric.replace('_', ' ').title())
#     plt.ylabel('Execution Time (ms)')
#     plt.title(title or f'Attention Performance: FlashInfer vs. PyTorch ({metric})')
#     plt.grid(True, alpha=0.3)
#     plt.legend()
    
#     # Add speedup text
#     for i, (x, y1, y2) in enumerate(zip(config_list, flashinfer_times, torch_times)):
#         speedup = y2 / y1
#         plt.annotate(f'{speedup:.1f}x', 
#                     xy=(x, (y1 + y2) / 2), 
#                     xytext=(5, 0), 
#                     textcoords='offset points',
#                     fontsize=8)
    
#     plt.tight_layout()
#     plt.savefig(f'attention_benchmark_{metric}.png')
#     plt.close()

# def run_profile_benchmarks():
#     """Run detailed profiling on FlashInfer attention implementation."""
#     print("Running detailed profiling...")
    
#     # Common parameters for profiling
#     profile_params = {
#         'batch_size': 1,
#         'num_heads': 16,
#         'head_dim': 64,
#         'num_queries': 64,
#         'cache_seq_len': 1024,
#         'sparsity': 0.5,
#         'causal': True,
#         'num_runs': 1,
#         'profile_mode': True
#     }
    
#     # Run profiling
#     benchmark_attention_implementations(**profile_params)
    
#     print("\nDetailed profiling completed!")

# def run_various_benchmarks():
#     """Run benchmarks with different configurations and plot results."""
#     print("Running benchmark suite...")
    
#     # Common parameters
#     base_params = {
#         'batch_size': 1,
#         'num_heads': 16,
#         'head_dim': 64,
#         'num_queries': 64,
#         'cache_seq_len': 1024,
#         'sparsity': 0.5,
#         'causal': True,
#         'num_runs': 5
#     }
    
#     # 1. Vary number of queries
#     query_sizes = [16, 32, 64, 128, 256]
#     flashinfer_times_q = []
#     torch_times_q = []
    
#     print("\nBenchmark 1: Varying number of queries")
#     for q in query_sizes:
#         print(f"\nTesting with {q} queries...")
#         params = base_params.copy()
#         params['num_queries'] = q
#         fi_times, torch_times, correct = benchmark_attention_implementations(**params)
#         flashinfer_times_q.append(np.mean(fi_times))
#         torch_times_q.append(np.mean(torch_times))
    
#     plot_benchmarks(query_sizes, flashinfer_times_q, torch_times_q, 'num_queries')
    
#     # 2. Vary cache sequence length
#     cache_lengths = [256, 512, 1024, 2048, 4096]
#     flashinfer_times_c = []
#     torch_times_c = []
    
#     print("\nBenchmark 2: Varying cache sequence length")
#     for c in cache_lengths:
#         print(f"\nTesting with cache length {c}...")
#         params = base_params.copy()
#         params['cache_seq_len'] = c
#         fi_times, torch_times, correct = benchmark_attention_implementations(**params)
#         flashinfer_times_c.append(np.mean(fi_times))
#         torch_times_c.append(np.mean(torch_times))
    
#     plot_benchmarks(cache_lengths, flashinfer_times_c, torch_times_c, 'cache_seq_len')
    
#     # 3. Vary sparsity level
#     sparsity_levels = [0.0, 0.25, 0.5, 0.75, 0.9]
#     flashinfer_times_s = []
#     torch_times_s = []
    
#     print("\nBenchmark 3: Varying sparsity level")
#     for s in sparsity_levels:
#         print(f"\nTesting with sparsity {s:.2f}...")
#         params = base_params.copy()
#         params['sparsity'] = s
#         fi_times, torch_times, correct = benchmark_attention_implementations(**params)
#         flashinfer_times_s.append(np.mean(fi_times))
#         torch_times_s.append(np.mean(torch_times))
    
#     plot_benchmarks(sparsity_levels, flashinfer_times_s, torch_times_s, 'sparsity')
    
#     # 4. Vary number of heads
#     head_counts = [8, 16, 32, 64]
#     flashinfer_times_h = []
#     torch_times_h = []
    
#     print("\nBenchmark 4: Varying number of attention heads")
#     for h in head_counts:
#         print(f"\nTesting with {h} heads...")
#         params = base_params.copy()
#         params['num_heads'] = h
#         fi_times, torch_times, correct = benchmark_attention_implementations(**params)
#         flashinfer_times_h.append(np.mean(fi_times))
#         torch_times_h.append(np.mean(torch_times))
    
#     plot_benchmarks(head_counts, flashinfer_times_h, torch_times_h, 'num_heads')
    
#     print("\nAll benchmarks completed!")

# if __name__ == "__main__":
#     # First run detailed profiling
#     run_profile_benchmarks()
    
#     # Single benchmark with detailed results
#     print("\nRunning detailed benchmark with default parameters...")
#     fi_times, torch_times, correct = benchmark_attention_implementations()
    
#     print(f"\nFlashInfer average time: {np.mean(fi_times):.3f} ms (std: {np.std(fi_times):.3f})")
#     print(f"PyTorch average time: {np.mean(torch_times):.3f} ms (std: {np.std(torch_times):.3f})")
#     print(f"Speedup: {np.mean(torch_times) / np.mean(fi_times):.2f}x")
    
#     # Run benchmarks with various parameters
#     run_various_benchmarks()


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

# Full FlashInfer implementation with all preprocessing steps
def full_flashinfer_attention_impl(query_states, K_Cache, V_Cache, key_states, value_states, 
                            causal=False, cache_seqlens=None, attention_mask=None,
                            workspace_size=128 * 1024 * 1024):
    """
    Complete FlashInfer attention implementation including all preprocessing steps.
    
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
    # Check input types
    assert query_states.dtype == torch.float16, f"query_states must be float16, got {query_states.dtype}"
    assert K_Cache.dtype == torch.float16 and V_Cache.dtype == torch.float16, "KV caches must be float16"
    
    B, L_q, H, D = query_states.shape
    device = query_states.device
    
    # Initialize cache_seqlens if not provided
    if cache_seqlens is None:
        cache_seqlens = [K_Cache.size(1)] * B
    
    outputs = []
    
    for b in range(B):
        off = cache_seqlens[b]
        
        # Update KV cache and get full sequence
        K_Cache[b, off:off+L_q] = key_states[b]
        V_Cache[b, off:off+L_q] = value_states[b]
        
        # Get full KV sequence including both cache and new tokens
        k_full = K_Cache[b, :off+L_q]  # [L_k, H, D]
        v_full = V_Cache[b, :off+L_q]  # [L_k, H, D]
        
        L_k = k_full.size(0)
        
        # Build attention mask
        # Token-level mask (causal + optional attention)
        idx_j = torch.arange(L_k, device=device).unsqueeze(0)  # [1, L_k]
        pos_i = torch.arange(L_q, device=device).unsqueeze(1)  # [L_q, 1]
        
        # Apply causal masking
        if causal:
            allow_causal = idx_j <= (off + pos_i)  # [L_q, L_k]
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
        
        # Create CSR-style indices for block size 1×1
        indptr = [0]
        indices = []
        for i in range(L_q):
            cols = torch.nonzero(allow[i], as_tuple=True)[0].tolist()
            indices.extend(cols)
            indptr.append(len(indices))
        
        indptr_tensor = torch.tensor(indptr, dtype=torch.int32, device=device)
        indices_tensor = torch.tensor(indices, dtype=torch.int32, device=device)
        
        # Create workspace and BlockSparseAttentionWrapper
        workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
        bsr = BlockSparseAttentionWrapper(workspace)
        
        # Plan and run sparse attention
        bsr.plan(
            indptr_tensor,
            indices_tensor,
            M=L_q,
            N=L_k,
            R=1,
            C=1,
            num_qo_heads=H,
            num_kv_heads=H,
            head_dim=D
        )
        
        # Run attention operation
        out_run = bsr.run(query_states[b], k_full, v_full)  # [L_q, H, D]
        
        outputs.append(out_run)
    
    # Stack outputs along batch dimension
    return torch.stack(outputs, dim=0)

# FlashInfer with only the core BSR run (excluding setup costs)
def bsr_only_flashinfer_impl(query_states, k_full, v_full, indptr_tensor, indices_tensor, bsr):
    """
    FlashInfer implementation with only the BSR run step, excluding setup costs.
    
    Args:
        query_states: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
        k_full: Full key tensor including cache and new tokens [L_k, num_heads, head_dim]
        v_full: Full value tensor including cache and new tokens [L_k, num_heads, head_dim]
        indptr_tensor: CSR-style indptr tensor
        indices_tensor: CSR-style indices tensor
        bsr: Initialized BlockSparseAttentionWrapper
        
    Returns:
        attn_output: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
    """
    # For this benchmark, we just run the BSR operation itself
    # We assume everything else has been set up already
    output = bsr.run(query_states[0], k_full, v_full)  # [L_q, H, D]
    
    # Since we're only running a single batch, wrap it in a batch dimension
    return output.unsqueeze(0)

def prepare_flashinfer_inputs(
    query, key, value, K_Cache, V_Cache,
    cache_seq_len, attention_mask=None, causal=True, 
    workspace_size=128 * 1024 * 1024, device="cuda"
):
    """
    Prepare all inputs needed for the BSR-only FlashInfer benchmark.
    
    Returns a tuple of prepared inputs and the BSR object.
    """
    B, L_q, H, D = query.shape
    assert B == 1, "Batch size must be 1 for this benchmark"
    
    # Update KV cache
    K_Cache_prep = K_Cache.clone()
    V_Cache_prep = V_Cache.clone()
    
    off = cache_seq_len
    K_Cache_prep[0, off:off+L_q] = key[0]
    V_Cache_prep[0, off:off+L_q] = value[0]
    
    # Get full KV sequence including both cache and new tokens
    k_full = K_Cache_prep[0, :off+L_q]  # [L_k, H, D]
    v_full = V_Cache_prep[0, :off+L_q]  # [L_k, H, D]
    
    L_k = k_full.size(0)
    
    # Build attention mask
    idx_j = torch.arange(L_k, device=device).unsqueeze(0)  # [1, L_k]
    pos_i = torch.arange(L_q, device=device).unsqueeze(1)  # [L_q, 1]
    
    # Apply causal masking
    if causal:
        allow_causal = idx_j <= (off + pos_i)  # [L_q, L_k]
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
    
    # Create CSR-style indices for block size 1×1
    indptr = [0]
    indices = []
    for i in range(L_q):
        cols = torch.nonzero(allow[i], as_tuple=True)[0].tolist()
        indices.extend(cols)
        indptr.append(len(indices))
    
    indptr_tensor = torch.tensor(indptr, dtype=torch.int32, device=device)
    indices_tensor = torch.tensor(indices, dtype=torch.int32, device=device)
    
    # Create workspace and BlockSparseAttentionWrapper
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
    bsr = BlockSparseAttentionWrapper(workspace)
    
    # Plan the attention operation
    bsr.plan(
        indptr_tensor,
        indices_tensor,
        M=L_q,
        N=L_k,
        R=1,
        C=1,
        num_qo_heads=H,
        num_kv_heads=H,
        head_dim=D
    )
    
    return query, k_full, v_full, indptr_tensor, indices_tensor, bsr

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
    verbose=True
):
    """
    Benchmark three attention implementations:
    1. Naive PyTorch attention
    2. Full FlashInfer (including all setup costs)
    3. BSR-only FlashInfer (just the core bsr.run operation)
    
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
        verbose: Whether to print detailed results
        
    Returns:
        times_naive: List of execution times for naive PyTorch
        times_full_flashinfer: List of execution times for full FlashInfer
        times_bsr_only: List of execution times for BSR-only FlashInfer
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
    
    # Apply causal mask if needed
    if causal:
        total_seq_len = num_queries + cache_seq_len
        idx_j = torch.arange(total_seq_len, device=device).unsqueeze(0)  # [1, L_k]
        pos_i = torch.arange(num_queries, device=device).unsqueeze(1)  # [L_q, 1]
        causal_mask = idx_j <= (cache_seq_len + pos_i)  # [L_q, L_k]
        combined_mask = causal_mask & attention_mask
    else:
        combined_mask = attention_mask
    
    # Prepare BSR-only inputs
    bsr_inputs = prepare_flashinfer_inputs(
        query, key, value, K_Cache.clone(), V_Cache.clone(),
        cache_seq_len, attention_mask, causal, device=device
    )
    
    # ---------- Time naive PyTorch implementation ----------
    times_naive = []
    
    # Warm-up run
    _ = naive_attention_impl(query, k_full_expanded, v_full_expanded, combined_mask)
    torch.cuda.synchronize()
    
    for _ in range(num_runs):
        torch.cuda.synchronize()
        start = time.time()
        
        out_naive = naive_attention_impl(query, k_full_expanded, v_full_expanded, combined_mask)
        
        torch.cuda.synchronize()
        end = time.time()
        times_naive.append((end - start) * 1000)  # ms
    
    # ---------- Time full FlashInfer implementation ----------
    times_full_flashinfer = []
    
    # Warm-up run
    _ = full_flashinfer_attention_impl(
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
        
        out_full_flashinfer = full_flashinfer_attention_impl(
            query, K_Cache_run, V_Cache_run, key, value,
            causal=causal, cache_seqlens=[cache_seq_len], 
            attention_mask=attention_mask
        )
        
        torch.cuda.synchronize()
        end = time.time()
        times_full_flashinfer.append((end - start) * 1000)  # ms
    
    # ---------- Time BSR-only FlashInfer implementation ----------
    q, k, v, indptr, indices, bsr = bsr_inputs
    times_bsr_only = []
    
    # Warm-up run
    _ = bsr_only_flashinfer_impl(q, k, v, indptr, indices, bsr)
    torch.cuda.synchronize()
    
    for _ in range(num_runs):
        torch.cuda.synchronize()
        start = time.time()
        
        out_bsr_only = bsr_only_flashinfer_impl(q, k, v, indptr, indices, bsr)
        
        torch.cuda.synchronize()
        end = time.time()
        times_bsr_only.append((end - start) * 1000)  # ms
    
    # Check correctness between all implementations
    abs_diff_naive_full = torch.abs(out_naive - out_full_flashinfer).max().item()
    rel_diff_naive_full = abs_diff_naive_full / (torch.abs(out_naive).max().item() + 1e-6)
    
    abs_diff_naive_bsr = torch.abs(out_naive - out_bsr_only).max().item()
    rel_diff_naive_bsr = abs_diff_naive_bsr / (torch.abs(out_naive).max().item() + 1e-6)
    
    abs_diff_full_bsr = torch.abs(out_full_flashinfer - out_bsr_only).max().item()
    rel_diff_full_bsr = abs_diff_full_bsr / (torch.abs(out_full_flashinfer).max().item() + 1e-6)
    
    is_correct = rel_diff_naive_full < 1e-3 and rel_diff_naive_bsr < 1e-3 and rel_diff_full_bsr < 1e-3
    
    if verbose:
        print(f"Naive PyTorch average time: {np.mean(times_naive):.3f} ms (std: {np.std(times_naive):.3f})")
        print(f"Full FlashInfer average time: {np.mean(times_full_flashinfer):.3f} ms (std: {np.std(times_full_flashinfer):.3f})")
        print(f"BSR-only FlashInfer average time: {np.mean(times_bsr_only):.3f} ms (std: {np.std(times_bsr_only):.3f})")
        
        print(f"Speedup (Naive vs Full FlashInfer): {np.mean(times_naive) / np.mean(times_full_flashinfer):.2f}x")
        print(f"Speedup (Naive vs BSR-only): {np.mean(times_naive) / np.mean(times_bsr_only):.2f}x")
        print(f"FlashInfer setup overhead: {np.mean(times_full_flashinfer) - np.mean(times_bsr_only):.3f} ms")
        print(f"Setup percentage: {(np.mean(times_full_flashinfer) - np.mean(times_bsr_only)) / np.mean(times_full_flashinfer) * 100:.1f}%")
        
        print(f"Max absolute difference (Naive vs Full): {abs_diff_naive_full:.6f}")
        print(f"Max relative difference (Naive vs Full): {rel_diff_naive_full:.6f}")
        print(f"Max absolute difference (Naive vs BSR-only): {abs_diff_naive_bsr:.6f}")
        print(f"Max relative difference (Naive vs BSR-only): {rel_diff_naive_bsr:.6f}")
        print(f"Max absolute difference (Full vs BSR-only): {abs_diff_full_bsr:.6f}")
        print(f"Max relative difference (Full vs BSR-only): {rel_diff_full_bsr:.6f}")
        print(f"Results match within tolerance: {is_correct}")
    
    return times_naive, times_full_flashinfer, times_bsr_only

def plot_benchmarks(config_list, naive_times, full_flashinfer_times, bsr_only_times, 
                    metric='num_queries', title=None, save_path=None):
    """
    Plot benchmark results comparing the three implementations.
    
    Args:
        config_list: List of configuration values (x-axis)
        naive_times: List of naive PyTorch execution times
        full_flashinfer_times: List of full FlashInfer execution times
        bsr_only_times: List of BSR-only FlashInfer execution times
        metric: Name of the configuration parameter being varied
        title: Optional title override
        save_path: Path to save the plot (if None, will use default naming)
    """
    plt.figure(figsize=(12, 8))
    plt.plot(config_list, naive_times, 'o-', label='Naive PyTorch')
    plt.plot(config_list, full_flashinfer_times, 's-', label='Full FlashInfer')
    plt.plot(config_list, bsr_only_times, '^-', label='BSR-only FlashInfer')
    
    plt.xlabel(metric.replace('_', ' ').title())
    plt.ylabel('Execution Time (ms)')
    plt.title(title or f'Attention Performance: Implementation Comparison ({metric})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Add speedup text for naive vs full flashinfer
    y_offset = max(max(naive_times), max(full_flashinfer_times), max(bsr_only_times)) * 0.05
    for i, (x, y1, y2, y3) in enumerate(zip(config_list, naive_times, full_flashinfer_times, bsr_only_times)):
        speedup_full = y1 / y2
        speedup_bsr = y1 / y3
        
        plt.annotate(f'Full: {speedup_full:.1f}x\nBSR: {speedup_bsr:.1f}x', 
                    xy=(x, y1 - y_offset), 
                    ha='center',
                    fontsize=8)
    
    plt.tight_layout()
    save_name = save_path or f'attention_benchmark_{metric}.png'
    plt.savefig(save_name)
    plt.close()

def run_benchmarks_and_save_results(output_file="flashinfer_benchmark_results.txt"):
    """
    Run comprehensive benchmarks and save results to a file.
    
    Args:
        output_file: Path to the output file
    """
    with open(output_file, 'w') as f:
        f.write("FlashInfer Benchmark Results\n")
        f.write("===========================\n\n")
        
        # Common parameters
        base_params = {
            'batch_size': 1,
            'num_heads': 16,
            'head_dim': 64,
            'num_queries': 64,
            'cache_seq_len': 1024,
            'sparsity': 0.5,
            'causal': True,
            'num_runs': 10,
            'verbose': False
        }
        
        # Baseline benchmark with default params
        f.write("Baseline Benchmark (Default Parameters)\n")
        f.write("-------------------------------------\n")
        base_naive, base_full, base_bsr = benchmark_attention_implementations(**base_params)
        
        f.write(f"Configuration: {base_params}\n")
        f.write(f"Naive PyTorch: {np.mean(base_naive):.3f} ms (std: {np.std(base_naive):.3f})\n")
        f.write(f"Full FlashInfer: {np.mean(base_full):.3f} ms (std: {np.std(base_full):.3f})\n")
        f.write(f"BSR-only FlashInfer: {np.mean(base_bsr):.3f} ms (std: {np.std(base_bsr):.3f})\n")
        f.write(f"Speedup (Naive vs Full): {np.mean(base_naive) / np.mean(base_full):.2f}x\n")
        f.write(f"Speedup (Naive vs BSR-only): {np.mean(base_naive) / np.mean(base_bsr):.2f}x\n")
        f.write(f"FlashInfer setup overhead: {np.mean(base_full) - np.mean(base_bsr):.3f} ms\n")
        f.write(f"Setup percentage: {(np.mean(base_full) - np.mean(base_bsr)) / np.mean(base_full) * 100:.1f}%\n\n")
        
        # 1. Vary number of queries
        query_sizes = [16, 32, 64, 128, 256, 512]
        naive_times_q = []
        full_times_q = []
        bsr_times_q = []
        
        f.write("\nVarying Number of Queries\n")
        f.write("----------------------\n")
        f.write("queries,naive_ms,full_flashinfer_ms,bsr_only_ms,naive_vs_full_speedup,naive_vs_bsr_speedup,setup_overhead_ms,setup_percentage\n")
        
        for q in query_sizes:
            print(f"Testing with {q} queries...")
            params = base_params.copy()
            params['num_queries'] = q
            
            naive_times, full_times, bsr_times = benchmark_attention_implementations(**params)
            
            naive_avg = np.mean(naive_times)
            full_avg = np.mean(full_times)
            bsr_avg = np.mean(bsr_times)
            
            naive_times_q.append(naive_avg)
            full_times_q.append(full_avg)
            bsr_times_q.append(bsr_avg)
            
            speedup_full = naive_avg / full_avg
            speedup_bsr = naive_avg / bsr_avg
            setup_overhead = full_avg - bsr_avg
            setup_pct = setup_overhead / full_avg * 100
            
            f.write(f"{q},{naive_avg:.3f},{full_avg:.3f},{bsr_avg:.3f},{speedup_full:.2f},{speedup_bsr:.2f},{setup_overhead:.3f},{setup_pct:.1f}\n")
        
        # Plot num_queries results
        plot_benchmarks(query_sizes, naive_times_q, full_times_q, bsr_times_q, 'num_queries')
        
        # 2. Vary cache sequence length
        cache_lengths = [256, 512, 1024, 2048, 4096, 8192]
        naive_times_c = []
        full_times_c = []
        bsr_times_c = []
        
        f.write("\nVarying Cache Sequence Length\n")
        f.write("---------------------------\n")
        f.write("cache_len,naive_ms,full_flashinfer_ms,bsr_only_ms,naive_vs_full_speedup,naive_vs_bsr_speedup,setup_overhead_ms,setup_percentage\n")
        
        for c in cache_lengths:
            print(f"Testing with cache length {c}...")
            params = base_params.copy()
            params['cache_seq_len'] = c
            
            naive_times, full_times, bsr_times = benchmark_attention_implementations(**params)
            
            naive_avg = np.mean(naive_times)
            full_avg = np.mean(full_times)
            bsr_avg = np.mean(bsr_times)
            
            naive_times_c.append(naive_avg)
            full_times_c.append(full_avg)
            bsr_times_c.append(bsr_avg)
            
            speedup_full = naive_avg / full_avg
            speedup_bsr = naive_avg / bsr_avg
            setup_overhead = full_avg - bsr_avg
            setup_pct = setup_overhead / full_avg * 100
            
            f.write(f"{c},{naive_avg:.3f},{full_avg:.3f},{bsr_avg:.3f},{speedup_full:.2f},{speedup_bsr:.2f},{setup_overhead:.3f},{setup_pct:.1f}\n")
        
        # Plot cache_seq_len results
        plot_benchmarks(cache_lengths, naive_times_c, full_times_c, bsr_times_c, 'cache_seq_len')
        
        # 3. Vary sparsity level
        sparsity_levels = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
        naive_times_s = []
        full_times_s = []
        bsr_times_s = []
        
        f.write("\nVarying Sparsity Level\n")
        f.write("--------------------\n")
        f.write("sparsity,naive_ms,full_flashinfer_ms,bsr_only_ms,naive_vs_full_speedup,naive_vs_bsr_speedup,setup_overhead_ms,setup_percentage\n")
        
        for s in sparsity_levels:
            print(f"Testing with sparsity {s:.2f}...")
            params = base_params.copy()
            params['sparsity'] = s
            
            naive_times, full_times, bsr_times = benchmark_attention_implementations(**params)
            
            naive_avg = np.mean(naive_times)
            full_avg = np.mean(full_times)
            bsr_avg = np.mean(bsr_times)
            
            naive_times_s.append(naive_avg)
            full_times_s.append(full_avg)
            bsr_times_s.append(bsr_avg)
            
            speedup_full = naive_avg / full_avg
            speedup_bsr = naive_avg / bsr_avg
            setup_overhead = full_avg - bsr_avg
            setup_pct = setup_overhead / full_avg * 100
            
            f.write(f"{s:.2f},{naive_avg:.3f},{full_avg:.3f},{bsr_avg:.3f},{speedup_full:.2f},{speedup_bsr:.2f},{setup_overhead:.3f},{setup_pct:.1f}\n")
        
        # Plot sparsity results
        plot_benchmarks(sparsity_levels, naive_times_s, full_times_s, bsr_times_s, 'sparsity')
        
        # 4. Vary number of heads
        head_counts = [8, 16, 32, 64, 128]
        naive_times_h = []
        full_times_h = []
        bsr_times_h = []
        
        f.write("\nVarying Number of Attention Heads\n")
        f.write("-------------------------------\n")
        f.write("num_heads,naive_ms,full_flashinfer_ms,bsr_only_ms,naive_vs_full_speedup,naive_vs_bsr_speedup,setup_overhead_ms,setup_percentage\n")
        
        for h in head_counts:
            print(f"Testing with {h} heads...")
            params = base_params.copy()
            params['num_heads'] = h
            
            naive_times, full_times, bsr_times = benchmark_attention_implementations(**params)
            
            naive_avg = np.mean(naive_times)
            full_avg = np.mean(full_times)
            bsr_avg = np.mean(bsr_times)
            
            naive_times_h.append(naive_avg)
            full_times_h.append(full_avg)
            bsr_times_h.append(bsr_avg)
            
            speedup_full = naive_avg / full_avg
            speedup_bsr = naive_avg / bsr_avg
            setup_overhead = full_avg - bsr_avg
            setup_pct = setup_overhead / full_avg * 100
            
            f.write(f"{h},{naive_avg:.3f},{full_avg:.3f},{bsr_avg:.3f},{speedup_full:.2f},{speedup_bsr:.2f},{setup_overhead:.3f},{setup_pct:.1f}\n")
        
        # Plot num_heads results
        plot_benchmarks(head_counts, naive_times_h, full_times_h, bsr_times_h, 'num_heads')
        
        # 5. Vary head dimension
        dim_sizes = [32, 64, 96, 128, 160]
        naive_times_d = []
        full_times_d = []
        bsr_times_d = []
        
        f.write("\nVarying Head Dimension\n")
        f.write("--------------------\n")
        f.write("head_dim,naive_ms,full_flashinfer_ms,bsr_only_ms,naive_vs_full_speedup,naive_vs_bsr_speedup,setup_overhead_ms,setup_percentage\n")
        
        for d in dim_sizes:
            print(f"Testing with head dimension {d}...")
            params = base_params.copy()
            params['head_dim'] = d
            
            naive_times, full_times, bsr_times = benchmark_attention_implementations(**params)
            
            naive_avg = np.mean(naive_times)
            full_avg = np.mean(full_times)
            bsr_avg = np.mean(bsr_times)
            
            naive_times_d.append(naive_avg)
            full_times_d.append(full_avg)
            bsr_times_d.append(bsr_avg)
            
            speedup_full = naive_avg / full_avg
            speedup_bsr = naive_avg / bsr_avg
            setup_overhead = full_avg - bsr_avg
            setup_pct = setup_overhead / full_avg * 100
            
            f.write(f"{d},{naive_avg:.3f},{full_avg:.3f},{bsr_avg:.3f},{speedup_full:.2f},{speedup_bsr:.2f},{setup_overhead:.3f},{setup_pct:.1f}\n")
        
        # Plot head_dim results
        plot_benchmarks(dim_sizes, naive_times_d, full_times_d, bsr_times_d, 'head_dim')
        
        # Summary analysis
        f.write("\nSummary Analysis\n")
        f.write("===============\n\n")
        
        # Calculate averages across all benchmarks
        avg_naive = np.mean([np.mean(base_naive)] + naive_times_q + naive_times_c + naive_times_s + naive_times_h + naive_times_d)
        avg_full = np.mean([np.mean(base_full)] + full_times_q + full_times_c + full_times_s + full_times_h + full_times_d)
        avg_bsr = np.mean([np.mean(base_bsr)] + bsr_times_q + bsr_times_c + bsr_times_s + bsr_times_h + bsr_times_d)
        
        avg_full_speedup = avg_naive / avg_full
        avg_bsr_speedup = avg_naive / avg_bsr
        avg_setup_overhead = avg_full - avg_bsr
        avg_setup_pct = avg_setup_overhead / avg_full * 100
        
        f.write(f"Average execution times:\n")
        f.write(f"  Naive PyTorch: {avg_naive:.3f} ms\n")
        f.write(f"  Full FlashInfer: {avg_full:.3f} ms\n")
        f.write(f"  BSR-only FlashInfer: {avg_bsr:.3f} ms\n\n")
        
        f.write(f"Average speedups:\n")
        f.write(f"  Naive vs Full FlashInfer: {avg_full_speedup:.2f}x\n")
        f.write(f"  Naive vs BSR-only FlashInfer: {avg_bsr_speedup:.2f}x\n\n")
        
        f.write(f"Average setup overhead: {avg_setup_overhead:.3f} ms\n")
        f.write(f"Average setup percentage: {avg_setup_pct:.1f}%\n\n")
        
        f.write("Key Findings:\n")
        
        # Find where FlashInfer is most effective
        max_full_speedup_q = max(naive_times_q) / min(full_times_q)
        max_full_speedup_c = max(naive_times_c) / min(full_times_c)
        max_full_speedup_s = max(naive_times_s) / min(full_times_s)
        max_full_speedup_h = max(naive_times_h) / min(full_times_h)
        max_full_speedup_d = max(naive_times_d) / min(full_times_d)
        
        max_speedups = [
            ("num_queries", max_full_speedup_q),
            ("cache_seq_len", max_full_speedup_c),
            ("sparsity", max_full_speedup_s),
            ("num_heads", max_full_speedup_h),
            ("head_dim", max_full_speedup_d)
        ]
        max_speedups.sort(key=lambda x: x[1], reverse=True)
        
        f.write(f"1. FlashInfer is most effective when varying {max_speedups[0][0]} (up to {max_speedups[0][1]:.2f}x speedup).\n")
        
        # Find where preprocessing overhead is highest
        max_pct_q = max((np.array(full_times_q) - np.array(bsr_times_q)) / np.array(full_times_q) * 100)
        max_pct_c = max((np.array(full_times_c) - np.array(bsr_times_c)) / np.array(full_times_c) * 100)
        max_pct_s = max((np.array(full_times_s) - np.array(bsr_times_s)) / np.array(full_times_s) * 100)
        max_pct_h = max((np.array(full_times_h) - np.array(bsr_times_h)) / np.array(full_times_h) * 100)
        max_pct_d = max((np.array(full_times_d) - np.array(bsr_times_d)) / np.array(full_times_d) * 100)
        
        max_pcts = [
            ("num_queries", max_pct_q),
            ("cache_seq_len", max_pct_c),
            ("sparsity", max_pct_s),
            ("num_heads", max_pct_h),
            ("head_dim", max_pct_d)
        ]
        max_pcts.sort(key=lambda x: x[1], reverse=True)
        
        f.write(f"2. Preprocessing overhead is highest when varying {max_pcts[0][0]} (up to {max_pcts[0][1]:.1f}% of total execution time).\n")
        
        # Analyze sparsity impact
        sparsity_impact = (naive_times_s[0] - naive_times_s[-1]) / naive_times_s[0] * 100
        f.write(f"3. Increasing sparsity from 0% to 95% reduces naive PyTorch execution time by {sparsity_impact:.1f}%.\n")
        
        # Find optimal configuration
        f.write(f"4. The BSR-only implementation shows that the core attention algorithm in FlashInfer is {avg_bsr_speedup:.2f}x faster than naive PyTorch on average.\n")
        
        f.write(f"5. Setup costs in FlashInfer account for {avg_setup_pct:.1f}% of total execution time on average.\n")
        
        f.write(f"\nAll benchmark results saved to: {output_file}\n")
        
    print(f"Benchmark results saved to: {output_file}")
    
    # Generate a combined plot for all metrics
    plt.figure(figsize=(15, 10))
    
    metrics = ['queries', 'cache_len', 'sparsity', 'heads', 'head_dim']
    data_values = [
        (query_sizes, naive_times_q, full_times_q, bsr_times_q),
        (cache_lengths, naive_times_c, full_times_c, bsr_times_c),
        (sparsity_levels, naive_times_s, full_times_s, bsr_times_s),
        (head_counts, naive_times_h, full_times_h, bsr_times_h),
        (dim_sizes, naive_times_d, full_times_d, bsr_times_d)
    ]
    
    for i, (title, data) in enumerate(zip(metrics, data_values)):
        plt.subplot(2, 3, i+1)
        x_vals, n_times, f_times, b_times = data
        
        plt.plot(x_vals, n_times, 'o-', label='Naive PyTorch')
        plt.plot(x_vals, f_times, 's-', label='Full FlashInfer')
        plt.plot(x_vals, b_times, '^-', label='BSR-only FlashInfer')
        
        plt.title(f'Varying {title}')
        plt.xlabel(title)
        plt.ylabel('Time (ms)')
        plt.grid(alpha=0.3)
        
        if i == 0:  # Only add legend to the first subplot
            plt.legend()
    
    plt.tight_layout()
    plt.savefig('flashinfer_benchmark_summary.png')
    plt.close()

def analyze_breakdown(output_file="flashinfer_breakdown.txt"):
    """
    Analyze the breakdown of FlashInfer execution time between setup and BSR run.
    
    Args:
        output_file: Path to the output file
    """
    # Use a larger number of query tokens to better profile the components
    params = {
        'batch_size': 1,
        'num_heads': 16,
        'head_dim': 64,
        'num_queries': 256,  # Larger query size for better profiling
        'cache_seq_len': 1024,
        'sparsity': 0.5,
        'num_runs': 20,
        'causal': False,
        'verbose': False
    }
    
    # Create inputs
    torch.manual_seed(42)
    query = torch.randn(params['batch_size'], params['num_queries'], params['num_heads'], params['head_dim'], dtype=torch.float16, device='cuda')
    key = torch.randn(params['batch_size'], params['num_queries'], params['num_heads'], params['head_dim'], dtype=torch.float16, device='cuda')
    value = torch.randn(params['batch_size'], params['num_queries'], params['num_heads'], params['head_dim'], dtype=torch.float16, device='cuda')
    
    kv_cache_size = params['cache_seq_len'] + params['num_queries']
    K_Cache = torch.randn(params['batch_size'], kv_cache_size, params['num_heads'], params['head_dim'], dtype=torch.float16, device='cuda')
    V_Cache = torch.randn(params['batch_size'], kv_cache_size, params['num_heads'], params['head_dim'], dtype=torch.float16, device='cuda')
    
    attention_mask = create_attention_mask(params['num_queries'], params['cache_seq_len'], sparsity=params['sparsity']).to('cuda')
    
    # Time each component separately
    # 1. KV Cache Update
    times_kv_update = []
    for _ in range(params['num_runs']):
        K_Cache_run = K_Cache.clone()
        V_Cache_run = V_Cache.clone()
        
        torch.cuda.synchronize()
        start = time.time()
        
        # Update KV cache
        off = params['cache_seq_len']
        K_Cache_run[0, off:off+params['num_queries']] = key[0]
        V_Cache_run[0, off:off+params['num_queries']] = value[0]
        
        # Get full KV sequence
        k_full = K_Cache_run[0, :off+params['num_queries']]
        v_full = V_Cache_run[0, :off+params['num_queries']]
        
        torch.cuda.synchronize()
        end = time.time()
        times_kv_update.append((end - start) * 1000)
    
    # 2. Build Attention Mask
    times_build_mask = []
    for _ in range(params['num_runs']):
        torch.cuda.synchronize()
        start = time.time()
        
        L_q = params['num_queries']
        L_k = params['cache_seq_len'] + params['num_queries']
        off = params['cache_seq_len']
        device = 'cuda'
        
        # Build attention mask
        idx_j = torch.arange(L_k, device=device).unsqueeze(0)
        pos_i = torch.arange(L_q, device=device).unsqueeze(1)
        
        if params['causal']:
            allow_causal = idx_j <= (off + pos_i)
        else:
            allow_causal = torch.ones((L_q, L_k), dtype=torch.bool, device=device)
        
        if attention_mask is not None:
            custom_mask = attention_mask.to(torch.bool)
            allow = allow_causal & custom_mask
        else:
            allow = allow_causal
        
        torch.cuda.synchronize()
        end = time.time()
        times_build_mask.append((end - start) * 1000)
    
    # 3. Create Sparse Indices
    L_q = params['num_queries']
    L_k = params['cache_seq_len'] + params['num_queries']
    off = params['cache_seq_len']
    device = 'cuda'
    
    # Pre-build the mask for timing the sparse indices creation
    idx_j = torch.arange(L_k, device=device).unsqueeze(0)
    pos_i = torch.arange(L_q, device=device).unsqueeze(1)
    
    if params['causal']:
        allow_causal = idx_j <= (off + pos_i)
    else:
        allow_causal = torch.ones((L_q, L_k), dtype=torch.bool, device=device)
    
    if attention_mask is not None:
        custom_mask = attention_mask.to(torch.bool)
        allow = allow_causal & custom_mask
    else:
        allow = allow_causal
    
    times_create_indices = []
    for _ in range(params['num_runs']):
        torch.cuda.synchronize()
        start = time.time()
        
        # Create CSR-style indices
        # indptr = [0]
        # indices = []
        # for i in range(L_q):
        #     cols = torch.nonzero(allow[i], as_tuple=True)[0].tolist()
        #     indices.extend(cols)
        #     indptr.append(len(indices))
        csr_matrix = allow.to_sparse_csr()
        indptr_tensor = csr_matrix.crow_indices()
        indices_tensor = csr_matrix.col_indices()
        
        torch.cuda.synchronize()
        end = time.time()
        times_create_indices.append((end - start) * 1000)
    
    # 4. Create Workspace and Plan
    workspace_size = 128 * 1024 * 1024
    
    # Pre-create indices for timing the planning
    indptr = [0]
    indices = []
    for i in range(L_q):
        cols = torch.nonzero(allow[i], as_tuple=True)[0].tolist()
        indices.extend(cols)
        indptr.append(len(indices))
    
    indptr_tensor = torch.tensor(indptr, dtype=torch.int32, device=device)
    indices_tensor = torch.tensor(indices, dtype=torch.int32, device=device)
    
    times_workspace_plan = []
    for _ in range(params['num_runs']):
        torch.cuda.synchronize()
        start = time.time()
        
        # Create workspace and plan
        workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
        bsr = BlockSparseAttentionWrapper(workspace)
        
        bsr.plan(
            indptr_tensor,
            indices_tensor,
            M=L_q,
            N=L_k,
            R=1,
            C=1,
            num_qo_heads=params['num_heads'],
            num_kv_heads=params['num_heads'],
            head_dim=params['head_dim']
        )
        
        torch.cuda.synchronize()
        end = time.time()
        times_workspace_plan.append((end - start) * 1000)
    
    # 5. BSR Run
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
    bsr = BlockSparseAttentionWrapper(workspace)
    
    bsr.plan(
        indptr_tensor,
        indices_tensor,
        M=L_q,
        N=L_k,
        R=1,
        C=1,
        num_qo_heads=params['num_heads'],
        num_kv_heads=params['num_heads'],
        head_dim=params['head_dim']
    )
    
    # Update KV cache to get full sequence
    K_Cache_run = K_Cache.clone()
    V_Cache_run = V_Cache.clone()
    off = params['cache_seq_len']
    K_Cache_run[0, off:off+params['num_queries']] = key[0]
    V_Cache_run[0, off:off+params['num_queries']] = value[0]
    k_full = K_Cache_run[0, :off+params['num_queries']]
    v_full = V_Cache_run[0, :off+params['num_queries']]
    
    times_bsr_run = []
    for _ in range(params['num_runs']):
        torch.cuda.synchronize()
        start = time.time()
        
        # Run BSR
        out_run = bsr.run(query[0], k_full, v_full)
        
        torch.cuda.synchronize()
        end = time.time()
        times_bsr_run.append((end - start) * 1000)
    
    # Save results
    with open(output_file, 'w') as f:
        f.write("FlashInfer Execution Time Breakdown\n")
        f.write("=================================\n\n")
        
        f.write(f"Configuration: num_queries={params['num_queries']}, cache_seq_len={params['cache_seq_len']}, num_heads={params['num_heads']}, head_dim={params['head_dim']}, sparsity={params['sparsity']}\n\n")
        
        components = [
            ("KV Cache Update", times_kv_update),
            ("Build Attention Mask", times_build_mask),
            ("Create Sparse Indices", times_create_indices),
            ("Create Workspace & Plan", times_workspace_plan),
            ("BSR Run", times_bsr_run)
        ]
        
        total_setup_time = np.mean(times_kv_update) + np.mean(times_build_mask) + np.mean(times_create_indices) + np.mean(times_workspace_plan)
        total_time = total_setup_time + np.mean(times_bsr_run)
        
        f.write("Component Breakdown:\n")
        f.write("-------------------\n")
        f.write("Component,Time (ms),% of Total\n")
        
        for name, times in components:
            avg_time = np.mean(times)
            pct = avg_time / total_time * 100
            f.write(f"{name},{avg_time:.3f},{pct:.1f}%\n")
        
        f.write(f"\nTotal Setup Time: {total_setup_time:.3f} ms ({total_setup_time/total_time*100:.1f}%)\n")
        f.write(f"Total BSR Run Time: {np.mean(times_bsr_run):.3f} ms ({np.mean(times_bsr_run)/total_time*100:.1f}%)\n")
        f.write(f"Total Execution Time: {total_time:.3f} ms\n\n")
        
        # Additional analysis
        f.write("Analysis:\n")
        f.write("---------\n")
        sorted_components = sorted(components, key=lambda x: np.mean(x[1]), reverse=True)
        f.write(f"1. The most expensive component is '{sorted_components[0][0]}' ({np.mean(sorted_components[0][1]):.3f} ms).\n")
        
        setup_pct = total_setup_time / total_time * 100
        f.write(f"2. Setup costs account for {setup_pct:.1f}% of the total execution time.\n")
        
        if setup_pct > 50:
            f.write("3. RECOMMENDATION: Optimizing setup costs should be prioritized over optimizing the BSR run itself.\n")
        else:
            f.write("3. RECOMMENDATION: The BSR run operation is the most significant component and should be the focus of optimization efforts.\n")
        
        # Create a pie chart of the components
        labels = [name for name, _ in components]
        sizes = [np.mean(times) for _, times in components]
        
        plt.figure(figsize=(10, 7))
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
        plt.axis('equal')
        plt.title('FlashInfer Execution Time Breakdown')
        plt.savefig('flashinfer_breakdown_pie.png')
        plt.close()
        
        f.write("\nA pie chart visualization has been saved to 'flashinfer_breakdown_pie.png'.\n")
    
    print(f"Execution time breakdown analysis saved to: {output_file}")

if __name__ == "__main__":
    # Run all benchmarks and save results to file
    run_benchmarks_and_save_results("flashinfer_benchmark_results.txt")
    
    # Run detailed breakdown analysis
    analyze_breakdown("flashinfer_breakdown.txt")
    
    print("All benchmarks completed successfully!")