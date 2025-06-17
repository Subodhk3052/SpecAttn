import torch
import time
import numpy as np
import matplotlib.pyplot as plt
from flashinfer import BlockSparseAttentionWrapper
import triton
import triton.language as tl
import os

# Macro/constant for results directory
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# FlexAttention imports (PyTorch 2.5+ required)
try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    _HAS_FLEX_ATTENTION = True
except ImportError:
    _HAS_FLEX_ATTENTION = False
    flex_attention = None
    create_block_mask = None

# ---------------------------------------------
# Triton Sparse Attention Kernel
# ---------------------------------------------

@triton.jit
def _sparse_attn_fwd(
    q_ptr,            # q tensor (fp16, bf16, **or fp32**) contiguous (Nq * H * D)
    k_ptr,            # k tensor (fp16, bf16, or fp32)  (Nk * H * D)
    v_ptr,            # v tensor (fp16, bf16, or fp32)  (Nk * H * D)
    row_ptr,          # int32[ Nq + 1 ]
    col_idx,          # int32[ nnz ]
    out_ptr,          # output tensor (same dtype as q_ptr) (Nq * H * D)
    scale: tl.constexpr,  # scale factor
    NUM_HEADS: tl.constexpr,
    HEAD_DIM:  tl.constexpr,
    BLOCK_K:   tl.constexpr,
):
    # Define LOG2E as a constant inside the kernel
    LOG2E: tl.constexpr = 1.4426950408889634
    
    # ---- program indices -------------------------------------------
    q_id = tl.program_id(0)        # 0 .. Nq‑1
    h_id = tl.program_id(1)        # 0 .. H‑1

    offs_d = tl.arange(0, HEAD_DIM)
    base_offset = (q_id * NUM_HEADS + h_id) * HEAD_DIM

    # ---- load query & cast to fp32 ---------------------------------
    q_vec = tl.load(q_ptr + base_offset + offs_d).to(tl.float32)

    # ---- CSR slice --------------------------------------------------
    row_start = tl.load(row_ptr + q_id)
    row_end   = tl.load(row_ptr + q_id + 1)
    nnz = row_end - row_start

    # ---- running statistics (fp32) ---------------------------------
    m_i = tl.full((1,), -float("inf"), tl.float32)  # log‑sum‑exp max
    l_i = tl.full((1,), 0.0, tl.float32)             # exp sum (start at 0)
    acc = tl.zeros((HEAD_DIM,), tl.float32)          # weighted value sum

    # ---- FIRST PASS : find row max ---------------------------------
    for start in tl.range(0, nnz, BLOCK_K):
        offs_k = tl.arange(0, BLOCK_K)
        mask_nz = offs_k < (nnz - start)
        
        # Load column indices with proper masking
        col = tl.load(col_idx + row_start + start + offs_k, mask=mask_nz, other=0)
        
        # Calculate K base addresses
        k_base = col * NUM_HEADS * HEAD_DIM + h_id * HEAD_DIM
        
        # Load K vectors and cast to fp32
        k_vecs = tl.load(k_ptr + k_base[:, None] + offs_d[None, :], mask=mask_nz[:, None], other=0.0).to(tl.float32)
        
        # Compute scores (Q @ K^T) * scale
        scores = tl.sum(k_vecs * q_vec[None, :], 1) * scale * LOG2E
        
        # Update max with proper masking
        masked_scores = tl.where(mask_nz, scores, -float("inf"))
        m_i = tl.maximum(m_i, tl.max(masked_scores, 0))

    # ---- SECOND PASS : accumulate weighted values ------------------
    for start in tl.range(0, nnz, BLOCK_K):
        offs_k = tl.arange(0, BLOCK_K)
        mask_nz = offs_k < (nnz - start)
        
        # Load column indices
        col = tl.load(col_idx + row_start + start + offs_k, mask=mask_nz, other=0)
        
        # Calculate base addresses
        k_base = col * NUM_HEADS * HEAD_DIM + h_id * HEAD_DIM
        
        # Load K and V vectors
        k_vecs = tl.load(k_ptr + k_base[:, None] + offs_d[None, :], mask=mask_nz[:, None], other=0.0).to(tl.float32)
        v_vecs = tl.load(v_ptr + k_base[:, None] + offs_d[None, :], mask=mask_nz[:, None], other=0.0).to(tl.float32)
        
        # Compute scores
        scores = tl.sum(k_vecs * q_vec[None, :], 1) * scale * LOG2E
        
        # Apply log-sum-exp trick: exp2(score - max)
        p = tl.math.exp2(scores - m_i)
        
        # Mask out invalid positions
        p = tl.where(mask_nz, p, 0.0)
        
        # Accumulate weighted values
        acc += tl.sum(v_vecs * p[:, None], 0)
        
        # Accumulate exp sum
        l_i += tl.sum(p, 0)

    # ---- write output ----------------------------------------------
    # Normalize by exp sum
    o_vec = acc / l_i  # fp32
    
    # Convert back to original dtype and store
    tl.store(out_ptr + base_offset + offs_d, o_vec.to(q_ptr.dtype.element_ty))


def sparse_attention_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    row_ptr: torch.Tensor,
    col_idx: torch.Tensor,
    scale: float = None,
    BLOCK_K: int = 32,
):
    """CSR‑masked scaled‑dot‑prod attention (forward, fp32 math)"""
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert row_ptr.dtype == torch.int32 and col_idx.dtype == torch.int32
    assert q.shape[1:] == k.shape[1:] == v.shape[1:]  # Same H, D
    
    scale = scale or (1.0 / (q.shape[-1] ** 0.5))
    
    Nq, H, D = q.shape
    out = torch.empty_like(q)
    num_warps = 4 if D <= 64 else 8

    _sparse_attn_fwd[(Nq, H)](
        q, k, v, row_ptr, col_idx, out,
        scale=scale,  # Pass scale directly as constexpr
        NUM_HEADS=H, HEAD_DIM=D, BLOCK_K=BLOCK_K,
        num_warps=num_warps, num_stages=2,
    )
    return out

# ---------------------------------------------
# Original FlashInfer and Naive implementations
# ---------------------------------------------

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
        
        
        # Apply causal masking
        if causal:
            idx_j = torch.arange(L_k, device=device).unsqueeze(0)  # [1, L_k]
            pos_i = torch.arange(L_q, device=device).unsqueeze(1)  # [L_q, 1]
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
        # indptr = [0]
        # indices = []
        # for i in range(L_q):
        #     cols = torch.nonzero(allow[i], as_tuple=True)[0].tolist()
        #     indices.extend(cols)
        #     indptr.append(len(indices))
        
        # indptr_tensor = torch.tensor(indptr, dtype=torch.int32, device=device)
        # indices_tensor = torch.tensor(indices, dtype=torch.int32, device=device)
        torch_csr = allow.to_sparse_csr()
        indptr_tensor = torch_csr.crow_indices().to(torch.int32)
        indices_tensor = torch_csr.col_indices().to(torch.int32)
        breakpoint()
        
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

# Triton sparse attention implementation wrapper
def triton_sparse_attention_impl(query_states, k_full, v_full, mask, scale=None):
    """
    Triton sparse attention implementation wrapper.
    
    Args:
        query_states: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
        k_full: Full key tensor including cache and new tokens [L_k, num_heads, head_dim]
        v_full: Full value tensor including cache and new tokens [L_k, num_heads, head_dim]
        row_ptr: CSR-style row pointer tensor [seq_len + 1]
        col_idx: CSR-style column indices tensor [nnz]
        scale: Attention scale factor
        
    Returns:
        attn_output: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
    """
    # Extract dimensions
    batch_size, seq_len, num_heads, head_dim = query_states.shape
    
    # Currently, we only support batch_size=1 for this implementation
    assert batch_size == 1, "Triton implementation currently supports batch_size=1 only"
    
    torch_csr = mask.to_sparse_csr()
    indptr_tensor = torch_csr.crow_indices().to(torch.int32)
    indices_tensor = torch_csr.col_indices().to(torch.int32)
    
    # Run triton sparse attention
    q_reshaped = query_states[0]  # [seq_len, num_heads, head_dim]
    output = sparse_attention_triton(q_reshaped, k_full, v_full, indptr_tensor, indices_tensor, scale)
    
    # Add batch dimension back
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
    torch_csr = allow.to_sparse_csr()
    indptr_tensor = torch_csr.crow_indices().to(torch.int32)
    indices_tensor = torch_csr.col_indices().to(torch.int32)
    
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

def prepare_triton_inputs(
    query, key, value, K_Cache, V_Cache,
    cache_seq_len, attention_mask=None, causal=False, device="cuda"
):
    """
    Prepare all inputs needed for the Triton sparse attention benchmark.
    
    Returns a tuple of prepared inputs for Triton.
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
    
    # Create CSR arrays for Triton
    row_ptr = torch.zeros(L_q + 1, dtype=torch.int32, device=device)
    col_idxs = []
    nnz = 0
    for i in range(L_q):
        cols = torch.nonzero(allow[i], as_tuple=False).squeeze(1).to(torch.int32)
        col_idxs.append(cols)
        nnz += cols.numel()
        row_ptr[i + 1] = nnz
    col_idx = torch.cat(col_idxs)
    
    scale = 1.0 / (D ** 0.5)
    
    return query, k_full, v_full, allow, scale

# Set global random seed and generate global random mask for FlexAttention
GLOBAL_RANDOM_SEED = 42

def generate_global_mask(num_queries, total_seq_len, sparsity, device):
    torch.manual_seed(GLOBAL_RANDOM_SEED)
    rand_row = torch.rand(total_seq_len, device=device)
    mask_row = rand_row >= sparsity
    # mask shape: [num_queries, total_seq_len]
    mask = mask_row.unsqueeze(0).expand(num_queries, total_seq_len)
    return mask

def flex_attention_impl(query, key, value, mask, device="cuda", block_mask=None):
    """
    FlexAttention implementation with block mask for sparsity.
    Args:
        query: [batch_size, seq_len, num_heads, head_dim]
        key: [batch_size, kv_seq_len, num_heads, head_dim]
        value: [batch_size, kv_seq_len, num_heads, head_dim]
        mask: torch.BoolTensor [seq_len, kv_seq_len] or [num_queries, total_seq_len]
        device: device string
        block_mask: precomputed block mask (optional)
    Returns:
        attn_output: [batch_size, seq_len, num_heads, head_dim]
    """
    if not _HAS_FLEX_ATTENTION:
        raise RuntimeError("FlexAttention is not available. Please use PyTorch 2.5+ and a compatible CUDA version.")
    B, H, L_q, D = query.shape
    _, H, L_k, _ = key.shape
    # FlexAttention expects [B, H, L, D]
    if block_mask is None:
        def mask_mod(b, h, q_idx, kv_idx):
            return mask[q_idx, kv_idx]
        block_mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=L_q, KV_LEN=L_k, device=device)
    out = flex_attention(query, key, value, block_mask=block_mask)
    # Return to [B, L, H, D]
    return out.permute(0, 2, 1, 3).contiguous()

def benchmark_attention_implementations(
    batch_size=1,
    num_heads=16,
    head_dim=64,
    num_queries=64,
    cache_seq_len=1024,
    sparsity=0.5,
    causal=False,
    num_runs=10,
    device="cuda",
    verbose=True
):
    """
    Benchmark six attention implementations:
    1. Naive PyTorch attention
    2. Full FlashInfer (including all setup costs)
    3. BSR-only FlashInfer (just the core bsr.run operation)
    4. Triton sparse attention
    5. FlexAttention (with block mask creation)
    6. FlexAttention (no block mask creation)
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
    attention_mask = generate_global_mask(num_queries, num_queries + cache_seq_len, sparsity, device)
    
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
    
    # Prepare Triton inputs
    triton_inputs = prepare_triton_inputs(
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
    
    # ---------- Time Triton sparse attention implementation ----------
    q_triton, k_triton, v_triton, mask, scale = triton_inputs
    times_triton = []
    
    # Warm-up run
    _ = triton_sparse_attention_impl(q_triton, k_triton, v_triton, mask, scale)
    torch.cuda.synchronize()
    
    for _ in range(num_runs):
        torch.cuda.synchronize()
        start = time.time()
        
        out_triton = triton_sparse_attention_impl(q_triton, k_triton, v_triton, mask, scale)
        
        torch.cuda.synchronize()
        end = time.time()
        times_triton.append((end - start) * 1000)  # ms
    
    # ---------- Time FlexAttention implementation (with block mask creation) ----------
    times_flex = []
    times_flex_noblockmask = []
    block_mask = None
    if _HAS_FLEX_ATTENTION:
        # Prepare inputs for FlexAttention: [B, L, H, D]
        flex_query = query
        flex_key = k_full_expanded
        flex_value = v_full_expanded
        flex_query = flex_query.permute(0, 2, 1, 3).contiguous()
        flex_key = flex_key.permute(0, 2, 1, 3).contiguous()
        flex_value = flex_value.permute(0, 2, 1, 3).contiguous()
        # Warm-up run (with block mask creation)
        _ = flex_attention_impl(flex_query, flex_key, flex_value, attention_mask, device=device)
        torch.cuda.synchronize()
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.time()
            out_flex = flex_attention_impl(flex_query, flex_key, flex_value, attention_mask, device=device)
            torch.cuda.synchronize()
            end = time.time()
            times_flex.append((end - start) * 1000)  # ms
        # Precompute block mask for no-blockmask-overhead timing
        def mask_mod(b, h, q_idx, kv_idx):
            return attention_mask[q_idx, kv_idx]
        block_mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=flex_query.shape[2], KV_LEN=flex_key.shape[2], device=device)
        # Warm-up run (no block mask creation)
        _ = flex_attention_impl(flex_query, flex_key, flex_value, attention_mask, device=device, block_mask=block_mask)
        torch.cuda.synchronize()
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.time()
            out_flex_noblockmask = flex_attention_impl(flex_query, flex_key, flex_value, attention_mask, device=device, block_mask=block_mask)
            torch.cuda.synchronize()
            end = time.time()
            times_flex_noblockmask.append((end - start) * 1000)  # ms
    else:
        times_flex = [float('nan')] * num_runs
        times_flex_noblockmask = [float('nan')] * num_runs
        out_flex = None
        out_flex_noblockmask = None
    
    # Check correctness between all implementations
    abs_diff_naive_full = torch.abs(out_naive - out_full_flashinfer).max().item()
    rel_diff_naive_full = abs_diff_naive_full / (torch.abs(out_naive).max().item() + 1e-6)
    
    abs_diff_naive_bsr = torch.abs(out_naive - out_bsr_only).max().item()
    rel_diff_naive_bsr = abs_diff_naive_bsr / (torch.abs(out_naive).max().item() + 1e-6)
    
    abs_diff_full_bsr = torch.abs(out_full_flashinfer - out_bsr_only).max().item()
    rel_diff_full_bsr = abs_diff_full_bsr / (torch.abs(out_full_flashinfer).max().item() + 1e-6)
    
    abs_diff_naive_triton = torch.abs(out_naive - out_triton).max().item()
    rel_diff_naive_triton = abs_diff_naive_triton / (torch.abs(out_naive).max().item() + 1e-6)
    
    abs_diff_triton_bsr = torch.abs(out_triton - out_bsr_only).max().item()
    rel_diff_triton_bsr = abs_diff_triton_bsr / (torch.abs(out_triton).max().item() + 1e-6)
    
    abs_diff_naive_flex = torch.abs(out_naive - out_flex).max().item() if out_flex is not None else float('nan')
    rel_diff_naive_flex = abs_diff_naive_flex / (torch.abs(out_naive).max().item() + 1e-6) if out_flex is not None else float('nan')
    
    abs_diff_naive_flex_noblockmask = torch.abs(out_naive - out_flex_noblockmask).max().item() if _HAS_FLEX_ATTENTION and out_flex_noblockmask is not None else float('nan')
    rel_diff_naive_flex_noblockmask = abs_diff_naive_flex_noblockmask / (torch.abs(out_naive).max().item() + 1e-6) if _HAS_FLEX_ATTENTION and out_flex_noblockmask is not None else float('nan')
    
    is_correct = (rel_diff_naive_full < 1e-2 and rel_diff_naive_bsr < 1e-2 and 
                  rel_diff_full_bsr < 1e-2 and rel_diff_naive_triton < 1e-2 and 
                  rel_diff_triton_bsr < 1e-2 and (rel_diff_naive_flex < 1e-2 if out_flex is not None else True) and (rel_diff_naive_flex_noblockmask < 1e-2 if out_flex_noblockmask is not None else True))
    
    if verbose:
        print(f"Naive PyTorch average time: {np.mean(times_naive):.3f} ms (std: {np.std(times_naive):.3f})")
        print(f"Full FlashInfer average time: {np.mean(times_full_flashinfer):.3f} ms (std: {np.std(times_full_flashinfer):.3f})")
        print(f"BSR-only FlashInfer average time: {np.mean(times_bsr_only):.3f} ms (std: {np.std(times_bsr_only):.3f})")
        print(f"Triton sparse attention average time: {np.mean(times_triton):.3f} ms (std: {np.std(times_triton):.3f})")
        
        print(f"Speedup (Naive vs Full FlashInfer): {np.mean(times_naive) / np.mean(times_full_flashinfer):.2f}x")
        print(f"Speedup (Naive vs BSR-only): {np.mean(times_naive) / np.mean(times_bsr_only):.2f}x")
        print(f"Speedup (Naive vs Triton): {np.mean(times_naive) / np.mean(times_triton):.2f}x")
        print(f"FlashInfer setup overhead: {np.mean(times_full_flashinfer) - np.mean(times_bsr_only):.3f} ms")
        print(f"Setup percentage: {(np.mean(times_full_flashinfer) - np.mean(times_bsr_only)) / np.mean(times_full_flashinfer) * 100:.1f}%")
        
        print(f"Max absolute difference (Naive vs Full): {abs_diff_naive_full:.6f}")
        print(f"Max relative difference (Naive vs Full): {rel_diff_naive_full:.6f}")
        print(f"Max absolute difference (Naive vs BSR-only): {abs_diff_naive_bsr:.6f}")
        print(f"Max relative difference (Naive vs BSR-only): {rel_diff_naive_bsr:.6f}")
        print(f"Max absolute difference (Naive vs Triton): {abs_diff_naive_triton:.6f}")
        print(f"Max relative difference (Naive vs Triton): {rel_diff_naive_triton:.6f}")
        print(f"Max absolute difference (Triton vs BSR-only): {abs_diff_triton_bsr:.6f}")
        print(f"Max relative difference (Triton vs BSR-only): {rel_diff_triton_bsr:.6f}")
        print(f"FlexAttention (with block mask creation) average time: {np.mean(times_flex):.3f} ms (std: {np.std(times_flex):.3f})")
        print(f"FlexAttention (no block mask creation) average time: {np.mean(times_flex_noblockmask):.3f} ms (std: {np.std(times_flex_noblockmask):.3f})")
        print(f"Speedup (Naive vs FlexAttention): {np.mean(times_naive) / np.mean(times_flex):.2f}x")
        print(f"Speedup (Naive vs FlexAttention no block mask): {np.mean(times_naive) / np.mean(times_flex_noblockmask):.2f}x")
        print(f"Max absolute difference (Naive vs FlexAttention no block mask): {abs_diff_naive_flex_noblockmask:.6f}")
        print(f"Max relative difference (Naive vs FlexAttention no block mask): {rel_diff_naive_flex_noblockmask:.6f}")
        print(f"Results match within tolerance: {is_correct}")
    
    return times_naive, times_full_flashinfer, times_bsr_only, times_triton, times_flex, times_flex_noblockmask

def plot_benchmarks(config_list, naive_times, full_flashinfer_times, bsr_only_times, triton_times, flex_times, flex_noblockmask_times,
                    metric='num_queries', title=None, save_path=None):
    """
    Plot benchmark results comparing the six implementations.
    """
    plt.figure(figsize=(12, 8))
    plt.plot(config_list, naive_times, 'o-', label='Naive PyTorch', linewidth=2)
    plt.plot(config_list, full_flashinfer_times, 's-', label='Full FlashInfer', linewidth=2)
    plt.plot(config_list, bsr_only_times, '^-', label='BSR-only FlashInfer', linewidth=2)
    plt.plot(config_list, triton_times, 'd-', label='Triton Sparse Attention', linewidth=2)
    plt.plot(config_list, flex_times, 'x-', label='FlexAttention (with block mask creation)', linewidth=2)
    plt.plot(config_list, flex_noblockmask_times, '+-', label='FlexAttention (no block mask creation)', linewidth=2)
    plt.xlabel(metric.replace('_', ' ').title())
    plt.ylabel('Execution Time (ms)')
    plt.title(title or f'Attention Performance: Implementation Comparison ({metric})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    y_offset = max(max(naive_times), max(full_flashinfer_times), max(bsr_only_times), max(triton_times), max(flex_times), max(flex_noblockmask_times)) * 0.05
    for i, (x, y1, y2, y3, y4, y5, y6) in enumerate(zip(config_list, naive_times, full_flashinfer_times, bsr_only_times, triton_times, flex_times, flex_noblockmask_times)):
        speedup_full = y1 / y2
        speedup_bsr = y1 / y3
        speedup_triton = y1 / y4
        speedup_flex = y1 / y5
        speedup_flex_noblockmask = y1 / y6
        plt.annotate(f'Full: {speedup_full:.1f}x\nBSR: {speedup_bsr:.1f}x\nTriton: {speedup_triton:.1f}x\nFlex: {speedup_flex:.1f}x\nFlexNBM: {speedup_flex_noblockmask:.1f}x', 
                    xy=(x, y1 - y_offset), 
                    ha='center',
                    fontsize=7)
    plt.tight_layout()
    save_name = save_path or f'attention_benchmark_{metric}.png'
    save_name = os.path.join(RESULTS_DIR, os.path.basename(save_name))
    plt.savefig(save_name)
    plt.close()

def run_benchmarks_and_save_results(output_file="enhanced_flashinfer_benchmark_results.txt"):
    """
    Run comprehensive benchmarks and save results to a file.
    
    Args:
        output_file: Path to the output file
    """
    output_file = os.path.join(RESULTS_DIR, os.path.basename(output_file))
    with open(output_file, 'w') as f:
        f.write("Enhanced FlashInfer + Triton Benchmark Results\n")
        f.write("=============================================\n\n")
        
        # Common parameters
        base_params = {
            'batch_size': 1,
            'num_heads': 16,
            'head_dim': 64,
            'num_queries': 64,
            'cache_seq_len': 1024,
            'sparsity': 0.9,
            'causal': False,
            'num_runs': 10,
            'verbose': False
        }
        
        # Baseline benchmark with default params
        f.write("Baseline Benchmark (Default Parameters)\n")
        f.write("-------------------------------------\n")
        base_naive, base_full, base_bsr, base_triton, base_flex, base_flex_noblockmask = benchmark_attention_implementations(**base_params)
        
        f.write(f"Configuration: {base_params}\n")
        f.write(f"Naive PyTorch: {np.mean(base_naive):.3f} ms (std: {np.std(base_naive):.3f})\n")
        f.write(f"Full FlashInfer: {np.mean(base_full):.3f} ms (std: {np.std(base_full):.3f})\n")
        f.write(f"BSR-only FlashInfer: {np.mean(base_bsr):.3f} ms (std: {np.std(base_bsr):.3f})\n")
        f.write(f"Triton Sparse Attention: {np.mean(base_triton):.3f} ms (std: {np.std(base_triton):.3f})\n")
        f.write(f"FlexAttention (with block mask creation): {np.mean(base_flex):.3f} ms (std: {np.std(base_flex):.3f})\n")
        f.write(f"FlexAttention (no block mask creation): {np.mean(base_flex_noblockmask):.3f} ms (std: {np.std(base_flex_noblockmask):.3f})\n")
        f.write(f"Speedup (Naive vs Full FlashInfer): {np.mean(base_naive) / np.mean(base_full):.2f}x\n")
        f.write(f"Speedup (Naive vs BSR-only): {np.mean(base_naive) / np.mean(base_bsr):.2f}x\n")
        f.write(f"Speedup (Naive vs Triton): {np.mean(base_naive) / np.mean(base_triton):.2f}x\n")
        f.write(f"FlashInfer setup overhead: {np.mean(base_full) - np.mean(base_bsr):.3f} ms\n")
        f.write(f"Setup percentage: {(np.mean(base_full) - np.mean(base_bsr)) / np.mean(base_full) * 100:.1f}%\n\n")
        
        # 1. Vary number of queries
        query_sizes = [16, 32, 64, 128, 256, 512]
        naive_times_q = []
        full_times_q = []
        bsr_times_q = []
        triton_times_q = []
        flex_times_q = []
        flex_noblockmask_times_q = []
        
        f.write("\nVarying Number of Queries\n")
        f.write("----------------------\n")
        f.write("queries,naive_ms,full_flashinfer_ms,bsr_only_ms,triton_ms,flex_ms,flex_noblockmask_ms,naive_vs_full_speedup,naive_vs_bsr_speedup,naive_vs_triton_speedup,naive_vs_flex_speedup,naive_vs_flex_noblockmask_speedup,setup_overhead_ms,setup_percentage\n")
        
        for q in query_sizes:
            print(f"Testing with {q} queries...")
            params = base_params.copy()
            params['num_queries'] = q
            
            naive_times, full_times, bsr_times, triton_times, flex_times, flex_noblockmask_times = benchmark_attention_implementations(**params)
            
            naive_avg = np.mean(naive_times)
            full_avg = np.mean(full_times)
            bsr_avg = np.mean(bsr_times)
            triton_avg = np.mean(triton_times)
            flex_avg = np.mean(flex_times)
            flex_noblockmask_avg = np.mean(flex_noblockmask_times)
            
            naive_times_q.append(naive_avg)
            full_times_q.append(full_avg)
            bsr_times_q.append(bsr_avg)
            triton_times_q.append(triton_avg)
            flex_times_q.append(flex_avg)
            flex_noblockmask_times_q.append(flex_noblockmask_avg)
            
            speedup_full = naive_avg / full_avg
            speedup_bsr = naive_avg / bsr_avg
            speedup_triton = naive_avg / triton_avg
            speedup_flex = naive_avg / flex_avg
            speedup_flex_noblockmask = naive_avg / flex_noblockmask_avg
            setup_overhead = full_avg - bsr_avg
            setup_pct = setup_overhead / full_avg * 100
            
            f.write(f"{q},{naive_avg:.3f},{full_avg:.3f},{bsr_avg:.3f},{triton_avg:.3f},{flex_avg:.3f},{flex_noblockmask_avg:.3f},{speedup_full:.2f},{speedup_bsr:.2f},{speedup_triton:.2f},{speedup_flex:.2f},{speedup_flex_noblockmask:.2f},{setup_overhead:.3f},{setup_pct:.1f}\n")
        
        # Plot num_queries results
        plot_benchmarks(query_sizes, naive_times_q, full_times_q, bsr_times_q, triton_times_q, flex_times_q, flex_noblockmask_times_q, 'num_queries')
        
        # 2. Vary cache sequence length
        cache_lengths = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
        naive_times_c = []
        full_times_c = []
        bsr_times_c = []
        triton_times_c = []
        flex_times_c = []
        flex_noblockmask_times_c = []
        
        f.write("\nVarying Cache Sequence Length\n")
        f.write("---------------------------\n")
        f.write("cache_len,naive_ms,full_flashinfer_ms,bsr_only_ms,triton_ms,flex_ms,flex_noblockmask_ms,naive_vs_full_speedup,naive_vs_bsr_speedup,naive_vs_triton_speedup,naive_vs_flex_speedup,naive_vs_flex_noblockmask_speedup,setup_overhead_ms,setup_percentage\n")
        
        for c in cache_lengths:
            print(f"Testing with cache length {c}...")
            params = base_params.copy()
            params['cache_seq_len'] = c
            
            naive_times, full_times, bsr_times, triton_times, flex_times, flex_noblockmask_times = benchmark_attention_implementations(**params)
            
            naive_avg = np.mean(naive_times)
            full_avg = np.mean(full_times)
            bsr_avg = np.mean(bsr_times)
            triton_avg = np.mean(triton_times)
            flex_avg = np.mean(flex_times)
            flex_noblockmask_avg = np.mean(flex_noblockmask_times)
            
            naive_times_c.append(naive_avg)
            full_times_c.append(full_avg)
            bsr_times_c.append(bsr_avg)
            triton_times_c.append(triton_avg)
            flex_times_c.append(flex_avg)
            flex_noblockmask_times_c.append(flex_noblockmask_avg)
            
            speedup_full = naive_avg / full_avg
            speedup_bsr = naive_avg / bsr_avg
            speedup_triton = naive_avg / triton_avg
            speedup_flex = naive_avg / flex_avg
            speedup_flex_noblockmask = naive_avg / flex_noblockmask_avg
            setup_overhead = full_avg - bsr_avg
            setup_pct = setup_overhead / full_avg * 100
            
            f.write(f"{c},{naive_avg:.3f},{full_avg:.3f},{bsr_avg:.3f},{triton_avg:.3f},{flex_avg:.3f},{flex_noblockmask_avg:.3f},{speedup_full:.2f},{speedup_bsr:.2f},{speedup_triton:.2f},{speedup_flex:.2f},{speedup_flex_noblockmask:.2f},{setup_overhead:.3f},{setup_pct:.1f}\n")
        
        # Plot cache_seq_len results
        plot_benchmarks(cache_lengths, naive_times_c, full_times_c, bsr_times_c, triton_times_c, flex_times_c, flex_noblockmask_times_c, 'cache_seq_len')
        
        # 3. Vary sparsity level
        sparsity_levels = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
        naive_times_s = []
        full_times_s = []
        bsr_times_s = []
        triton_times_s = []
        flex_times_s = []
        flex_noblockmask_times_s = []
        
        f.write("\nVarying Sparsity Level\n")
        f.write("--------------------\n")
        f.write("sparsity,naive_ms,full_flashinfer_ms,bsr_only_ms,triton_ms,flex_ms,flex_noblockmask_ms,naive_vs_full_speedup,naive_vs_bsr_speedup,naive_vs_triton_speedup,naive_vs_flex_speedup,naive_vs_flex_noblockmask_speedup,setup_overhead_ms,setup_percentage\n")
        
        for s in sparsity_levels:
            print(f"Testing with sparsity {s:.2f}...")
            params = base_params.copy()
            params['sparsity'] = s
            
            naive_times, full_times, bsr_times, triton_times, flex_times, flex_noblockmask_times = benchmark_attention_implementations(**params)
            
            naive_avg = np.mean(naive_times)
            full_avg = np.mean(full_times)
            bsr_avg = np.mean(bsr_times)
            triton_avg = np.mean(triton_times)
            flex_avg = np.mean(flex_times)
            flex_noblockmask_avg = np.mean(flex_noblockmask_times)
            
            naive_times_s.append(naive_avg)
            full_times_s.append(full_avg)
            bsr_times_s.append(bsr_avg)
            triton_times_s.append(triton_avg)
            flex_times_s.append(flex_avg)
            flex_noblockmask_times_s.append(flex_noblockmask_avg)
            
            speedup_full = naive_avg / full_avg
            speedup_bsr = naive_avg / bsr_avg
            speedup_triton = naive_avg / triton_avg
            speedup_flex = naive_avg / flex_avg
            speedup_flex_noblockmask = naive_avg / flex_noblockmask_avg
            setup_overhead = full_avg - bsr_avg
            setup_pct = setup_overhead / full_avg * 100
            
            f.write(f"{s:.2f},{naive_avg:.3f},{full_avg:.3f},{bsr_avg:.3f},{triton_avg:.3f},{flex_avg:.3f},{flex_noblockmask_avg:.3f},{speedup_full:.2f},{speedup_bsr:.2f},{speedup_triton:.2f},{speedup_flex:.2f},{speedup_flex_noblockmask:.2f},{setup_overhead:.3f},{setup_pct:.1f}\n")
        
        # Plot sparsity results
        plot_benchmarks(sparsity_levels, naive_times_s, full_times_s, bsr_times_s, triton_times_s, flex_times_s, flex_noblockmask_times_s, 'sparsity')
        
        # 4. Vary number of heads
        head_counts = [8, 16, 32, 64]
        naive_times_h = []
        full_times_h = []
        bsr_times_h = []
        triton_times_h = []
        flex_times_h = []
        flex_noblockmask_times_h = []
        
        f.write("\nVarying Number of Attention Heads\n")
        f.write("-------------------------------\n")
        f.write("num_heads,naive_ms,full_flashinfer_ms,bsr_only_ms,triton_ms,flex_ms,flex_noblockmask_ms,naive_vs_full_speedup,naive_vs_bsr_speedup,naive_vs_triton_speedup,naive_vs_flex_speedup,naive_vs_flex_noblockmask_speedup,setup_overhead_ms,setup_percentage\n")
        
        for h in head_counts:
            print(f"Testing with {h} heads...")
            params = base_params.copy()
            params['num_heads'] = h
            
            naive_times, full_times, bsr_times, triton_times, flex_times, flex_noblockmask_times = benchmark_attention_implementations(**params)
            
            naive_avg = np.mean(naive_times)
            full_avg = np.mean(full_times)
            bsr_avg = np.mean(bsr_times)
            triton_avg = np.mean(triton_times)
            flex_avg = np.mean(flex_times)
            flex_noblockmask_avg = np.mean(flex_noblockmask_times)
            
            naive_times_h.append(naive_avg)
            full_times_h.append(full_avg)
            bsr_times_h.append(bsr_avg)
            triton_times_h.append(triton_avg)
            flex_times_h.append(flex_avg)
            flex_noblockmask_times_h.append(flex_noblockmask_avg)
            
            speedup_full = naive_avg / full_avg
            speedup_bsr = naive_avg / bsr_avg
            speedup_triton = naive_avg / triton_avg
            speedup_flex = naive_avg / flex_avg
            speedup_flex_noblockmask = naive_avg / flex_noblockmask_avg
            setup_overhead = full_avg - bsr_avg
            setup_pct = setup_overhead / full_avg * 100
            
            f.write(f"{h},{naive_avg:.3f},{full_avg:.3f},{bsr_avg:.3f},{triton_avg:.3f},{flex_avg:.3f},{flex_noblockmask_avg:.3f},{speedup_full:.2f},{speedup_bsr:.2f},{speedup_triton:.2f},{speedup_flex:.2f},{speedup_flex_noblockmask:.2f},{setup_overhead:.3f},{setup_pct:.1f}\n")
        
        # Plot num_heads results
        plot_benchmarks(head_counts, naive_times_h, full_times_h, bsr_times_h, triton_times_h, flex_times_h, flex_noblockmask_times_h, 'num_heads')
        
        # 5. Vary head dimension
        dim_sizes = [32, 64, 128]
        naive_times_d = []
        full_times_d = []
        bsr_times_d = []
        triton_times_d = []
        flex_times_d = []
        flex_noblockmask_times_d = []
        
        f.write("\nVarying Head Dimension\n")
        f.write("--------------------\n")
        f.write("head_dim,naive_ms,full_flashinfer_ms,bsr_only_ms,triton_ms,flex_ms,flex_noblockmask_ms,naive_vs_full_speedup,naive_vs_bsr_speedup,naive_vs_triton_speedup,naive_vs_flex_speedup,naive_vs_flex_noblockmask_speedup,setup_overhead_ms,setup_percentage\n")
        
        for d in dim_sizes:
            print(f"Testing with head dimension {d}...")
            params = base_params.copy()
            params['head_dim'] = d
            
            naive_times, full_times, bsr_times, triton_times, flex_times, flex_noblockmask_times = benchmark_attention_implementations(**params)
            
            naive_avg = np.mean(naive_times)
            full_avg = np.mean(full_times)
            bsr_avg = np.mean(bsr_times)
            triton_avg = np.mean(triton_times)
            flex_avg = np.mean(flex_times)
            flex_noblockmask_avg = np.mean(flex_noblockmask_times)
            
            naive_times_d.append(naive_avg)
            full_times_d.append(full_avg)
            bsr_times_d.append(bsr_avg)
            triton_times_d.append(triton_avg)
            flex_times_d.append(flex_avg)
            flex_noblockmask_times_d.append(flex_noblockmask_avg)
            
            speedup_full = naive_avg / full_avg
            speedup_bsr = naive_avg / bsr_avg
            speedup_triton = naive_avg / triton_avg
            speedup_flex = naive_avg / flex_avg
            speedup_flex_noblockmask = naive_avg / flex_noblockmask_avg
            setup_overhead = full_avg - bsr_avg
            setup_pct = setup_overhead / full_avg * 100
            
            f.write(f"{d},{naive_avg:.3f},{full_avg:.3f},{bsr_avg:.3f},{triton_avg:.3f},{flex_avg:.3f},{flex_noblockmask_avg:.3f},{speedup_full:.2f},{speedup_bsr:.2f},{speedup_triton:.2f},{speedup_flex:.2f},{speedup_flex_noblockmask:.2f},{setup_overhead:.3f},{setup_pct:.1f}\n")
        
        # Plot head_dim results
        plot_benchmarks(dim_sizes, naive_times_d, full_times_d, bsr_times_d, triton_times_d, flex_times_d, flex_noblockmask_times_d, 'head_dim')
        
        # Summary analysis
        f.write("\nSummary Analysis\n")
        f.write("===============\n\n")
        
        # Calculate averages across all benchmarks
        all_naive = [np.mean(base_naive)] + naive_times_q + naive_times_c + naive_times_s + naive_times_h + naive_times_d
        all_full = [np.mean(base_full)] + full_times_q + full_times_c + full_times_s + full_times_h + full_times_d
        all_bsr = [np.mean(base_bsr)] + bsr_times_q + bsr_times_c + bsr_times_s + bsr_times_h + bsr_times_d
        all_triton = [np.mean(base_triton)] + triton_times_q + triton_times_c + triton_times_s + triton_times_h + triton_times_d
        all_flex = [np.mean(base_flex)] + flex_times_q + flex_times_c + flex_times_s + flex_times_h + flex_times_d
        all_flex_noblockmask = [np.mean(base_flex_noblockmask)] + flex_noblockmask_times_q + flex_noblockmask_times_c + flex_noblockmask_times_s + flex_noblockmask_times_h + flex_noblockmask_times_d
        
        avg_naive = np.mean(all_naive)
        avg_full = np.mean(all_full)
        avg_bsr = np.mean(all_bsr)
        avg_triton = np.mean(all_triton)
        avg_flex = np.mean(all_flex)
        avg_flex_noblockmask = np.mean(all_flex_noblockmask)
        
        avg_full_speedup = avg_naive / avg_full
        avg_bsr_speedup = avg_naive / avg_bsr
        avg_triton_speedup = avg_naive / avg_triton
        avg_flex_speedup = avg_naive / avg_flex
        avg_flex_noblockmask_speedup = avg_naive / avg_flex_noblockmask
        avg_setup_overhead = avg_full - avg_bsr
        avg_setup_pct = avg_setup_overhead / avg_full * 100
        
        f.write(f"Average execution times:\n")
        f.write(f"  Naive PyTorch: {avg_naive:.3f} ms\n")
        f.write(f"  Full FlashInfer: {avg_full:.3f} ms\n")
        f.write(f"  BSR-only FlashInfer: {avg_bsr:.3f} ms\n")
        f.write(f"  Triton Sparse Attention: {avg_triton:.3f} ms\n")
        f.write(f"  FlexAttention (with block mask creation): {avg_flex:.3f} ms\n")
        f.write(f"  FlexAttention (no block mask creation): {avg_flex_noblockmask:.3f} ms\n")
        
        f.write(f"Average speedups:\n")
        f.write(f"  Naive vs Full FlashInfer: {avg_full_speedup:.2f}x\n")
        f.write(f"  Naive vs BSR-only FlashInfer: {avg_bsr_speedup:.2f}x\n")
        f.write(f"  Naive vs Triton Sparse Attention: {avg_triton_speedup:.2f}x\n")
        f.write(f"  Naive vs FlexAttention (with block mask creation): {avg_flex_speedup:.2f}x\n")
        f.write(f"  Naive vs FlexAttention (no block mask creation): {avg_flex_noblockmask_speedup:.2f}x\n")
        
        f.write(f"Average setup overhead: {avg_setup_overhead:.3f} ms\n")
        f.write(f"Average setup percentage: {avg_setup_pct:.1f}%\n\n")
        
        f.write("Key Findings:\n")
        
        # Compare Triton vs other implementations
        triton_vs_bsr_ratio = avg_triton / avg_bsr
        triton_vs_full_ratio = avg_triton / avg_full
        
        f.write(f"1. Triton sparse attention is {triton_vs_bsr_ratio:.2f}x {'faster' if triton_vs_bsr_ratio < 1 else 'slower'} than BSR-only FlashInfer on average.\n")
        f.write(f"2. Triton sparse attention is {triton_vs_full_ratio:.2f}x {'faster' if triton_vs_full_ratio < 1 else 'slower'} than full FlashInfer on average.\n")
        
        # Find best performing implementation
        implementations = [
            ("Naive PyTorch", avg_naive),
            ("Full FlashInfer", avg_full),
            ("BSR-only FlashInfer", avg_bsr),
            ("Triton Sparse Attention", avg_triton),
            ("FlexAttention (with block mask creation)", avg_flex),
            ("FlexAttention (no block mask creation)", avg_flex_noblockmask)
        ]
        implementations.sort(key=lambda x: x[1])
        
        f.write(f"3. Performance ranking (fastest to slowest): {', '.join([impl[0] for impl in implementations])}\n")
        
        # Analyze sparsity impact on different implementations
        triton_sparsity_impact = (triton_times_s[0] - triton_times_s[-1]) / triton_times_s[0] * 100
        bsr_sparsity_impact = (bsr_times_s[0] - bsr_times_s[-1]) / bsr_times_s[0] * 100
        
        f.write(f"4. Sparsity impact (0% to 95% sparsity):\n")
        f.write(f"   - Triton: {triton_sparsity_impact:.1f}% performance improvement\n")
        f.write(f"   - BSR-only FlashInfer: {bsr_sparsity_impact:.1f}% performance improvement\n")
        
        f.write(f"5. Setup costs in FlashInfer account for {avg_setup_pct:.1f}% of total execution time on average.\n")
        
        f.write(f"\nAll benchmark results saved to: {output_file}\n")
        
    print(f"Enhanced benchmark results saved to: {output_file}")
    
    # Generate a combined plot for all metrics
    plt.figure(figsize=(18, 12))
    
    metrics = ['queries', 'cache_len', 'sparsity', 'heads', 'head_dim']
    data_values = [
        (query_sizes, naive_times_q, full_times_q, bsr_times_q, triton_times_q, flex_times_q, flex_noblockmask_times_q),
        (cache_lengths, naive_times_c, full_times_c, bsr_times_c, triton_times_c, flex_times_c, flex_noblockmask_times_c),
        (sparsity_levels, naive_times_s, full_times_s, bsr_times_s, triton_times_s, flex_times_s, flex_noblockmask_times_s),
        (head_counts, naive_times_h, full_times_h, bsr_times_h, triton_times_h, flex_times_h, flex_noblockmask_times_h),
        (dim_sizes, naive_times_d, full_times_d, bsr_times_d, triton_times_d, flex_times_d, flex_noblockmask_times_d)
    ]
    
    for i, (title, data) in enumerate(zip(metrics, data_values)):
        plt.subplot(2, 3, i+1)
        x_vals, n_times, f_times, b_times, t_times, fx_times, fx_noblockmask_times = data
        
        plt.plot(x_vals, n_times, 'o-', label='Naive PyTorch', linewidth=2)
        plt.plot(x_vals, f_times, 's-', label='Full FlashInfer', linewidth=2)
        plt.plot(x_vals, b_times, '^-', label='BSR-only FlashInfer', linewidth=2)
        plt.plot(x_vals, t_times, 'd-', label='Triton Sparse Attention', linewidth=2)
        plt.plot(x_vals, fx_times, 'x-', label='FlexAttention (with block mask creation)', linewidth=2)
        plt.plot(x_vals, fx_noblockmask_times, '+-', label='FlexAttention (no block mask creation)', linewidth=2)
        
        plt.title(f'Varying {title}')
        plt.xlabel(title)
        plt.ylabel('Time (ms)')
        plt.grid(alpha=0.3)
        
        if i == 0:  # Only add legend to the first subplot
            plt.legend()
    
    plt.tight_layout()
    summary_path = os.path.join(RESULTS_DIR, 'enhanced_flashinfer_benchmark_summary.png')
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    plt.close()

def analyze_triton_vs_flashinfer(output_file="triton_vs_flashinfer_analysis.txt"):
    """
    Detailed analysis comparing Triton vs FlashInfer performance characteristics.
    
    Args:
        output_file: Path to the output file
    """
    output_file = os.path.join(RESULTS_DIR, os.path.basename(output_file))
    base_params = {
        'batch_size': 1,
        'num_heads': 16,
        'head_dim': 64,
        'num_queries': 64,
        'cache_seq_len': 1024,
        'sparsity': 0.7,
        'causal': False,
        'num_runs': 10,
        'verbose': False
    }
    with open(output_file, 'w') as f:
        f.write("Triton vs FlashInfer Detailed Analysis\n")
        f.write("=====================================\n\n")
        
        # Test different sparsity levels for detailed comparison
        sparsity_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
        
        f.write("Sparsity Impact Analysis\n")
        f.write("----------------------\n")
        f.write("sparsity,triton_ms,bsr_only_ms,triton_vs_bsr_ratio,speedup_triton,speedup_bsr\n")
        
        triton_times = []
        bsr_times = []
        
        for sparsity in sparsity_levels:
            print(f"Analyzing sparsity level: {sparsity:.2f}")
            params = base_params.copy()
            params['sparsity'] = sparsity
            
            naive_times, full_times, bsr_only_times, triton_sparse_times, flex_times, flex_noblockmask_times = benchmark_attention_implementations(**params)
            
            triton_avg = np.mean(triton_sparse_times)
            bsr_avg = np.mean(bsr_only_times)
            naive_avg = np.mean(naive_times)
            
            triton_times.append(triton_avg)
            bsr_times.append(bsr_avg)
            
            triton_vs_bsr_ratio = triton_avg / bsr_avg
            speedup_triton = naive_avg / triton_avg
            speedup_bsr = naive_avg / bsr_avg
            
            f.write(f"{sparsity:.2f},{triton_avg:.3f},{bsr_avg:.3f},{triton_vs_bsr_ratio:.3f},{speedup_triton:.2f},{speedup_bsr:.2f}\n")
        
        # Find crossover point where Triton becomes better than BSR
        crossover_sparsity = None
        for i, sparsity in enumerate(sparsity_levels):
            if triton_times[i] < bsr_times[i]:
                crossover_sparsity = sparsity
                break
        
        f.write(f"\nCrossover Analysis:\n")
        if crossover_sparsity is not None:
            f.write(f"Triton becomes faster than BSR-only FlashInfer at sparsity level: {crossover_sparsity:.2f}\n")
        else:
            f.write("Triton is never faster than BSR-only FlashInfer in the tested sparsity range.\n")
        
        # Memory efficiency analysis
        f.write(f"\nMemory Efficiency Analysis:\n")
        f.write(f"BSR-only FlashInfer uses block-sparse representation with 1x1 blocks\n")
        f.write(f"Triton uses CSR sparse representation\n")
        
        # Calculate approximate memory usage for different sparsity levels
        dense_elements = base_params['num_queries'] * (base_params['cache_seq_len'] + base_params['num_queries'])
        f.write(f"Dense attention matrix elements: {dense_elements}\n")
        
        for sparsity in [0.5, 0.8, 0.9, 0.95]:
            sparse_elements = int(dense_elements * (1 - sparsity))
            csr_memory = sparse_elements * 4 + (base_params['num_queries'] + 1) * 4  # indices + row_ptr
            f.write(f"Sparsity {sparsity:.2f}: ~{sparse_elements} non-zero elements, CSR memory: ~{csr_memory/1024:.1f} KB\n")
        
        # Performance scaling analysis
        f.write(f"\nPerformance Scaling Analysis:\n")
        f.write(f"Testing with varying problem sizes at fixed sparsity (0.5):\n")
        f.write("problem_size,triton_ms,bsr_ms,triton_vs_bsr_ratio\n")
        
        problem_sizes = [(32, 512), (64, 1024), (128, 2048), (256, 4096)]
        for num_q, cache_len in problem_sizes:
            params = base_params.copy()
            params['num_queries'] = num_q
            params['cache_seq_len'] = cache_len
            params['sparsity'] = 0.5
            
            print(f"Testing problem size: {num_q} queries, {cache_len} cache length")
            
            try:
                _, _, bsr_only_times, triton_sparse_times, flex_times, flex_noblockmask_times = benchmark_attention_implementations(**params)
                
                triton_avg = np.mean(triton_sparse_times)
                bsr_avg = np.mean(bsr_only_times)
                ratio = triton_avg / bsr_avg
                
                f.write(f"({num_q},{cache_len}),{triton_avg:.3f},{bsr_avg:.3f},{ratio:.3f}\n")
            except Exception as e:
                f.write(f"({num_q},{cache_len}),ERROR,ERROR,ERROR  # {str(e)}\n")
        
        # Algorithm complexity analysis
        f.write(f"\nAlgorithmic Complexity Analysis:\n")
        f.write(f"Triton Implementation:\n")
        f.write(f"  - Two-pass algorithm: max finding + accumulation\n")
        f.write(f"  - Memory access pattern: gather from K/V based on column indices\n")
        f.write(f"  - Computation: O(nnz * head_dim) where nnz = non-zero elements\n")
        f.write(f"  - Memory bandwidth: depends on sparsity pattern locality\n\n")
        
        f.write(f"FlashInfer BSR Implementation:\n")
        f.write(f"  - Block-sparse representation with 1x1 blocks\n")
        f.write(f"  - Optimized for GPU memory hierarchy\n")
        f.write(f"  - Computation: O(nnz * head_dim) with optimized memory access\n")
        f.write(f"  - Memory bandwidth: optimized for coalesced access patterns\n\n")
        
        # Recommendations
        f.write(f"Recommendations:\n")
        f.write(f"==============\n")
        f.write(f"1. Use Triton sparse attention when:\n")
        f.write(f"   - Sparsity is very high (>95%)\n")
        f.write(f"   - You need custom sparse patterns not supported by FlashInfer\n")
        f.write(f"   - You want to experiment with different attention mechanisms\n\n")
        
        f.write(f"2. Use FlashInfer BSR when:\n")
        f.write(f"   - You need maximum performance for moderate sparsity levels\n")
        f.write(f"   - You're using standard attention patterns (causal, sliding window)\n")
        f.write(f"   - Memory efficiency is critical\n\n")
        
        f.write(f"3. Use Naive PyTorch when:\n")
        f.write(f"   - Problem sizes are very small\n")
        f.write(f"   - You need maximum flexibility and debugging capability\n")
        f.write(f"   - Prototyping new attention mechanisms\n\n")
        
    print(f"Triton vs FlashInfer analysis saved to: {output_file}")
    
    # Create sparsity comparison plot
    plt.figure(figsize=(12, 8))
    plt.plot(sparsity_levels, triton_times, 'o-', label='Triton Sparse Attention', linewidth=2, markersize=6)
    plt.plot(sparsity_levels, bsr_times, 's-', label='BSR-only FlashInfer', linewidth=2, markersize=6)
    
    plt.xlabel('Sparsity Level')
    plt.ylabel('Execution Time (ms)')
    plt.title('Triton vs FlashInfer Performance vs Sparsity')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Add crossover point if it exists
    if crossover_sparsity is not None:
        crossover_idx = sparsity_levels.index(crossover_sparsity)
        plt.axvline(x=crossover_sparsity, color='red', linestyle='--', alpha=0.7, 
                   label=f'Crossover at {crossover_sparsity:.2f}')
        plt.legend()
    
    plt.tight_layout()
    sparsity_plot_path = os.path.join(RESULTS_DIR, 'triton_vs_flashinfer_sparsity_comparison.png')
    plt.savefig(sparsity_plot_path, dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    print("Starting enhanced benchmarks with Triton sparse attention...")
    
    # Run all benchmarks and save results to file
    run_benchmarks_and_save_results("enhanced_flashinfer_benchmark_results.txt")
    
    # Run detailed Triton vs FlashInfer analysis
    analyze_triton_vs_flashinfer("triton_vs_flashinfer_analysis.txt")
    
    print("All enhanced benchmarks completed successfully!")
    print("\nGenerated files:")
    print("- enhanced_flashinfer_benchmark_results.txt")
    print("- triton_vs_flashinfer_analysis.txt")
    print("- enhanced_flashinfer_benchmark_summary.png")
    print("- triton_vs_flashinfer_sparsity_comparison.png")
    print("- Individual benchmark plots for each metric")