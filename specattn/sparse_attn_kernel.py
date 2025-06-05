import triton
import triton.language as tl
import torch

"""
Sparse Attention (forward, fp32 math) – Triton implementation
-------------------------------------------------------------
Now **all arithmetic inside the kernel is promoted to float‑32**:

* Q/K/V are loaded in their storage type (typically fp16) and immediately
  cast to `tl.float32`.
* Accumulator, max‑tracker, exp‑sum, and softmax numerics are fp32.
* Only the final output vector is converted back to the original dtype
  when writing to `out_ptr`.

This improves numerical robustness at the cost of some throughput /
bandwidth.  The public API and CSR mask handling remain identical.
"""

# ---------------------------------------------
# Triton kernel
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


# ---------------------------------------------
# Python front‑end wrapper
# ---------------------------------------------

def sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    row_ptr: torch.Tensor,
    col_idx: torch.Tensor,
    scale: float | None = None,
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
# Quick validation
# ---------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    Nq, Nk, H, D = 128, 256, 8, 64
    density = 0.05
    device = "cuda"

    # Random binary mask (True=keep)
    mask = (torch.rand(Nq, Nk, device=device) < density)

    # Build CSR arrays
    row_ptr = torch.zeros(Nq + 1, dtype=torch.int32, device=device)
    col_idxs = []
    nnz = 0
    for i in range(Nq):
        cols = torch.nonzero(mask[i], as_tuple=False).squeeze(1).to(torch.int32)
        col_idxs.append(cols)
        nnz += cols.numel()
        row_ptr[i + 1] = nnz
    col_idx = torch.cat(col_idxs)

    # Test with different dtypes
    for dtype in [torch.float16, torch.bfloat16, torch.float32]:
        print(f"\nTesting with dtype: {dtype}")
        
        q = torch.randn(Nq, H, D, device=device, dtype=dtype)
        k = torch.randn(Nk, H, D, device=device, dtype=dtype)
        v = torch.randn(Nk, H, D, device=device, dtype=dtype)

        out_sparse = sparse_attention(q, k, v, row_ptr, col_idx)

        # Dense fp32 reference
        scale = 1.0 / (D ** 0.5)
        scores = torch.einsum("qhd,khd->qhk", q.float(), k.float()) * scale
        scores = scores.masked_fill(~mask.unsqueeze(1), -float("inf"))
        probs = torch.softmax(scores, dim=-1)
        ref_out = torch.einsum("qhk,khd->qhd", probs, v.float()).to(dtype)

        # Allow slightly higher tolerance for fp16
        atol = 1e-3 
        rtol = 1e-3
        
        torch.testing.assert_close(out_sparse, ref_out, atol=atol, rtol=rtol)
        print(f"✓ Sparse attention kernel matches dense reference for {dtype}")
    
    print("\n✓ All tests passed!")