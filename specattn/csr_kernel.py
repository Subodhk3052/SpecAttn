"""
dense_mask_to_csr.py
--------------------
Convert a dense CUDA mask  (M × N, dtype = bool / int8 / int32)
to its CSR structure:

    indptr  – int32[M + 1]  cumulative row pointer
    indices – int32[nnz]    column index for each True entry

No `values` array is emitted (the mask already implies 1s).

Run this file directly for a quick correctness smoke-test.
"""

import torch
import triton
import triton.language as tl

# ─────────────────────────────────────────────────────────────────────────────
# 1️⃣ Pass-1  –  count non-zeros in each row
# ─────────────────────────────────────────────────────────────────────────────
@triton.jit
def _count_nnz_per_row_kernel(
    mask_ptr,               # *const T   mask[0,0]
    nnz_per_row_ptr,        # *mut  int32 nnz_per_row[0]
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_COLS: tl.constexpr,   # columns processed per iteration
):
    row = tl.program_id(0)                      # one program ↔ one row
    offs = tl.arange(0, BLOCK_COLS)             # vectorised col indices

    nnz = tl.zeros((), dtype=tl.int32)

    for start in range(0, N, BLOCK_COLS):
        cols     = start + offs
        valid    = cols < N
        vals     = tl.load(mask_ptr + row * N + cols,
                           mask=valid, other=0)
        nnz     += tl.sum(vals, axis=0)

    tl.store(nnz_per_row_ptr + row, nnz)


# ─────────────────────────────────────────────────────────────────────────────
# 2️⃣ Pass-2  –  write column indices (vectorised, mask + atomics only)
# ─────────────────────────────────────────────────────────────────────────────
@triton.jit
def _write_indices_kernel(
    mask_ptr,               # *const T   mask[0,0]
    indptr_cursor_ptr,      # *mut  int32 running cursor per row (len = M)
    indices_ptr,            # *mut  int32 output indices
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,   # elements handled by each program
):
    pid   = tl.program_id(0)
    offs  = pid * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)

    valid = offs < M * N
    rows  = offs // N
    cols  = offs %  N

    vals  = tl.load(mask_ptr + offs, mask=valid, other=0)
    nz    = (vals != 0) & valid          # active lanes = real non-zeros

    ones  = tl.full_like(rows, 1, dtype=tl.int32)

    # Atomically grab write-slot for every non-zero lane
    old_slots = tl.atomic_add(indptr_cursor_ptr + rows, ones, mask=nz)

    # Store column indices at the slots obtained
    tl.store(indices_ptr + old_slots, cols, mask=nz)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: prefix sum (exclusive) on GPU or CPU
# ─────────────────────────────────────────────────────────────────────────────
def _prefix_sum(nnz_per_row: torch.Tensor) -> torch.Tensor:
    indptr = torch.empty(nnz_per_row.numel() + 1,
                         dtype=torch.int32,
                         device=nnz_per_row.device)
    indptr[0]  = 0
    indptr[1:] = torch.cumsum(nnz_per_row, dim=0)
    return indptr


# ─────────────────────────────────────────────────────────────────────────────
# Public API  –  dense → CSR
# ─────────────────────────────────────────────────────────────────────────────
def dense_mask_to_csr(mask: torch.Tensor, *,
                      block_cols: int = 128,
                      block_elems: int = 256):
    """
    Parameters
    ----------
    mask : (M, N) CUDA tensor, dtype bool / int8 / int32
    block_cols  : cols processed per row in pass-1
    block_elems : elements processed per program in pass-2

    Returns
    -------
    indptr  : int32[M + 1]
    indices : int32[nnz]
    """
    assert mask.is_cuda and mask.dim() == 2,  "mask must be a 2-D CUDA tensor"
    assert mask.dtype in (torch.bool, torch.int8, torch.int32)

    M, N   = mask.shape
    device = mask.device

    # ---- Pass-1: per-row NNZ counts ---------------------------------------
    nnz_per_row = torch.empty(M, dtype=torch.int32, device=device)
    _count_nnz_per_row_kernel[(M,)](
        mask, nnz_per_row,
        M, N,
        BLOCK_COLS=block_cols
    )

    # ---- Prefix sum → indptr ----------------------------------------------
    indptr         = _prefix_sum(nnz_per_row)
    indptr_cursor  = indptr.clone()            # will be mutated by atomics

    nnz_total = indptr[-1].item()
    indices   = torch.empty(nnz_total, dtype=torch.int32, device=device)

    # ---- Pass-2: fill 'indices' -------------------------------------------
    grid2 = ( (M * N + block_elems - 1) // block_elems , )
    _write_indices_kernel[grid2](
        mask,
        indptr_cursor,
        indices,
        M, N,
        BLOCK_ELEMS=block_elems
    )

    return indptr, indices


# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test (run `python dense_mask_to_csr.py`)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    torch.manual_seed(0)

    M, N = 6, 11
    dense = (torch.rand(M, N, device="cuda") > 0.65).to(torch.int8)

    indptr, indices = dense_mask_to_csr(dense)

    # reference via torch.nonzero
    nz = torch.nonzero(dense, as_tuple=False)
    indptr_ref = torch.zeros(M + 1, dtype=torch.int32, device="cuda")
    binc = torch.bincount(nz[:, 0], minlength=M).to(torch.int32)
    indptr_ref[1:] = torch.cumsum(binc, 0)
    indices_ref = nz[:, 1]

    ok = (torch.equal(indptr, indptr_ref) and
          torch.equal(indices.sort()[0], indices_ref.sort()[0]))
    print("CSR conversion correct ✅" if ok else "❌ Something went wrong")
