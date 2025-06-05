import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse.csgraph import csgraph_from_masked
import time
import triton
import triton.language as tl

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@triton.jit
def count_nnz_per_row_kernel(
    mask_ptr,
    row_counts_ptr,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Count number of non-zeros per row."""
    row_idx = tl.program_id(0)
    if row_idx >= n_rows:
        return
    
    count = 0
    for col_start in range(0, n_cols, BLOCK_SIZE):
        col_end = min(col_start + BLOCK_SIZE, n_cols)
        cols = col_start + tl.arange(0, BLOCK_SIZE)
        mask = cols < col_end
        
        # Load mask values
        offsets = row_idx * n_cols + cols
        values = tl.load(mask_ptr + offsets, mask=mask, other=0)
        
        # Count non-zeros in this block
        count += tl.sum(values.to(tl.int32))
    
    tl.store(row_counts_ptr + row_idx, count)

@triton.jit
def fill_csr_kernel(
    mask_ptr,
    col_indices_ptr,
    row_ptr_ptr,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Fill CSR column indices based on the mask."""
    row_idx = tl.program_id(0)
    if row_idx >= n_rows:
        return
    
    # Get starting position for this row
    row_start = tl.load(row_ptr_ptr + row_idx)
    current_pos = row_start
    
    # Process each column sequentially (simpler approach)
    for col_idx in range(n_cols):
        offset = row_idx * n_cols + col_idx
        value = tl.load(mask_ptr + offset)
        
        if value:
            tl.store(col_indices_ptr + current_pos, col_idx)
            current_pos += 1

@triton.jit
def fill_csr_simple_kernel(
    mask_ptr,
    col_indices_ptr,
    row_ptr_ptr,
    n_rows,
    n_cols,
):
    """Fill CSR column indices - simple sequential approach."""
    row_idx = tl.program_id(0)
    if row_idx >= n_rows:
        return
    
    # Get starting position for this row
    row_start = tl.load(row_ptr_ptr + row_idx)
    write_pos = row_start
    
    # Process each column sequentially
    for col_idx in range(n_cols):
        offset = row_idx * n_cols + col_idx
        value = tl.load(mask_ptr + offset)
        
        if value:
            tl.store(col_indices_ptr + write_pos, col_idx)
            write_pos += 1

def triton_to_csr(mask_np):
    """Convert boolean mask to CSR format using Triton kernels."""
    n_rows, n_cols = mask_np.shape
    
    # Convert to torch tensor
    mask_tensor = torch.tensor(mask_np, dtype=torch.bool, device=device)
    
    # Count non-zeros per row
    row_counts = torch.zeros(n_rows, dtype=torch.int32, device=device)
    
    BLOCK_SIZE = 256
    grid = (n_rows,)
    
    count_nnz_per_row_kernel[grid](
        mask_tensor,
        row_counts,
        n_rows,
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    # Compute row pointers (cumulative sum)
    row_ptr = torch.zeros(n_rows + 1, dtype=torch.int32, device=device)
    row_ptr[1:] = torch.cumsum(row_counts, dim=0)
    
    # Total number of non-zeros
    nnz = row_ptr[-1].item()
    
    # Allocate column indices array
    col_indices = torch.zeros(nnz, dtype=torch.int32, device=device)
    
    # Fill column indices using simple kernel
    fill_csr_simple_kernel[grid](
        mask_tensor,
        col_indices,
        row_ptr,
        n_rows,
        n_cols,
    )
    
    return row_ptr, col_indices

def generate_mask(size, sparsity):
    """Generates a boolean mask of shape (5, size) with given sparsity."""
    total = 5 * size
    num_zeros = int(total * sparsity)
    num_ones = total - num_zeros
    flat = np.array([1] * num_ones + [0] * num_zeros, dtype=bool)
    np.random.shuffle(flat)
    return flat.reshape(5, size)

def torch_to_csr(mask_np):
    """Convert to PyTorch CSR format on GPU."""
    mask_tensor = torch.tensor(mask_np, dtype=torch.bool, device=device)
    mask_float = mask_tensor.to(torch.float32)
    csr = mask_float.to_sparse_csr()
    return csr

def scipy_to_csr(mask_np):
    """Convert to SciPy CSR format."""
    return sp.csr_matrix(mask_np.astype(np.float32))

def compare_torch_scipy(torch_csr, scipy_csr):
    """Compares PyTorch CSR and SciPy CSR matrices."""
    return (
        np.allclose(torch_csr.values().cpu().numpy(), scipy_csr.data)
        and np.array_equal(torch_csr.col_indices().cpu().numpy(), scipy_csr.indices)
        and np.array_equal(torch_csr.crow_indices().cpu().numpy(), scipy_csr.indptr)
    )

def compare_triton_scipy(triton_indptr, triton_indices, scipy_csr):
    """Compares Triton CSR with SciPy CSR matrices."""
    return (
        np.array_equal(triton_indices.cpu().numpy(), scipy_csr.indices)
        and np.array_equal(triton_indptr.cpu().numpy(), scipy_csr.indptr)
    )

def benchmark(sizes, sparsity_levels, num_runs=5):
    print(f"{'Size':>6} {'Sparsity':>10} {'Torch (ms)':>12} {'SciPy (ms)':>12} {'Triton (ms)':>13} {'Torch==SciPy':>14} {'Triton==SciPy':>15}")
    
    for size in sizes:
        for sparsity in sparsity_levels:
            torch_times = []
            scipy_times = []
            triton_times = []
            torch_eq = None
            triton_eq = None
            for _ in range(num_runs):
                mask = generate_mask(size, sparsity)
                # Torch
                start = time.time()
                torch_csr = torch_to_csr(mask)
                torch_time = (time.time() - start) * 1000
                torch_times.append(torch_time)

                # SciPy
                start = time.time()
                scipy_csr = scipy_to_csr(mask)
                scipy_time = (time.time() - start) * 1000
                scipy_times.append(scipy_time)

                # Triton
                start = time.time()
                triton_indptr, triton_indices = triton_to_csr(mask)
                triton_time = (time.time() - start) * 1000
                triton_times.append(triton_time)

                # Only check equality on the first run (since mask changes every run)
                if torch_eq is None:
                    torch_eq = compare_torch_scipy(torch_csr, scipy_csr)
                if triton_eq is None:
                    triton_eq = compare_triton_scipy(triton_indptr, triton_indices, scipy_csr)

            avg_torch = sum(torch_times) / num_runs
            avg_scipy = sum(scipy_times) / num_runs
            avg_triton = sum(triton_times) / num_runs

            print(f"{size:>6} {sparsity:>10.2f} {avg_torch:>12.2f} {avg_scipy:>12.2f} {avg_triton:>13.2f} {str(torch_eq):>14} {str(triton_eq):>15}")

if __name__ == "__main__":
    sizes = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 65536*2, 65536*4]
    sparsity_levels = [0.25, 0.5, 0.75, 0.9, 0.95]
    benchmark(sizes, sparsity_levels)


# import numpy as np
# import torch
# import scipy.sparse as sp
# from scipy.sparse.csgraph import csgraph_from_masked
# import time
# import triton
# import triton.language as tl

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# @triton.jit
# def count_nnz_per_row_kernel(
#     mask_ptr,
#     row_counts_ptr,
#     n_rows,
#     n_cols,
#     BLOCK_SIZE: tl.constexpr,
# ):
#     """Count number of non-zeros per row."""
#     row_idx = tl.program_id(0)
#     if row_idx >= n_rows:
#         return
    
#     count = 0
#     for col_start in range(0, n_cols, BLOCK_SIZE):
#         col_end = min(col_start + BLOCK_SIZE, n_cols)
#         cols = col_start + tl.arange(0, BLOCK_SIZE)
#         mask = cols < col_end
        
#         # Load mask values
#         offsets = row_idx * n_cols + cols
#         values = tl.load(mask_ptr + offsets, mask=mask, other=0)
        
#         # Count non-zeros in this block
#         count += tl.sum(values.to(tl.int32))
    
#     tl.store(row_counts_ptr + row_idx, count)

# @triton.jit
# def fill_csr_kernel(
#     mask_ptr,
#     col_indices_ptr,
#     row_ptr_ptr,
#     n_rows,
#     n_cols,
#     BLOCK_SIZE: tl.constexpr,
# ):
#     """Fill CSR column indices based on the mask."""
#     row_idx = tl.program_id(0)
#     if row_idx >= n_rows:
#         return
    
#     # Get starting position for this row
#     row_start = tl.load(row_ptr_ptr + row_idx)
#     current_pos = row_start
    
#     # Process each column sequentially (simpler approach)
#     for col_idx in range(n_cols):
#         offset = row_idx * n_cols + col_idx
#         value = tl.load(mask_ptr + offset)
        
#         if value:
#             tl.store(col_indices_ptr + current_pos, col_idx)
#             current_pos += 1

# @triton.jit
# def fill_csr_cumsum_kernel(
#     mask_ptr,
#     cum_mask_ptr,
#     col_indices_ptr,
#     row_ptr_ptr,
#     n_rows,
#     n_cols,
#     BLOCK_SIZE: tl.constexpr,
# ):
#     """Fill CSR column indices using cumulative sum approach."""
#     row_idx = tl.program_id(0)
#     col_block = tl.program_id(1)
#     col_start = col_block * BLOCK_SIZE

#     for i in tl.range(0, BLOCK_SIZE):
#         col_idx = col_start + i
#         if (row_idx < n_rows) and (col_idx < n_cols):
#             # Check if this position has a non-zero value
#             offset = row_idx * n_cols + col_idx
#             mask_value = tl.load(mask_ptr + offset)
#             if mask_value:
#                 # Get the cumulative position (1-indexed from cumsum)
#                 cum_pos = tl.load(cum_mask_ptr + offset)
#                 # Get row start position
#                 row_start = tl.load(row_ptr_ptr + row_idx)
#                 # Write column index at the correct position
#                 # cum_pos - 1 because cumsum is 1-indexed for non-zeros
#                 write_pos = row_start + cum_pos - 1
#                 tl.store(col_indices_ptr + write_pos, col_idx)

# def triton_to_csr(mask_np, BLOCK_SIZE=1024):
#     """Convert boolean mask to CSR format using Triton kernels."""
#     n_rows, n_cols = mask_np.shape
#     # Convert to torch tensor
#     mask_tensor = torch.tensor(mask_np, dtype=torch.bool, device=device)
#     # Compute cumulative sum along rows (dim=1) to get positions
#     mask_int = mask_tensor.to(torch.int32)
#     cum_mask = torch.cumsum(mask_int, dim=1)
#     # Count non-zeros per row (last cumsum value per row)
#     row_counts = cum_mask[:, -1]  # Last element of each row gives total count
#     # Compute row pointers (cumulative sum across rows)
#     row_ptr = torch.zeros(n_rows + 1, dtype=torch.int32, device=device)
#     row_ptr[1:] = torch.cumsum(row_counts, dim=0)
#     # Total number of non-zeros
#     nnz = row_ptr[-1].item()
#     # Allocate column indices array
#     col_indices = torch.zeros(nnz, dtype=torch.int32, device=device)
#     # Fill column indices using cumsum-based kernel
#     grid = (n_rows, (n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE)
#     fill_csr_cumsum_kernel[grid](
#         mask_tensor,
#         cum_mask,
#         col_indices,
#         row_ptr,
#         n_rows,
#         n_cols,
#         BLOCK_SIZE,
#     )
#     return row_ptr, col_indices

# def generate_mask(size, sparsity):
#     """Generates a boolean mask of shape (5, size) with given sparsity."""
#     total = 5 * size
#     num_zeros = int(total * sparsity)
#     num_ones = total - num_zeros
#     flat = np.array([1] * num_ones + [0] * num_zeros, dtype=bool)
#     np.random.shuffle(flat)
#     return flat.reshape(5, size)

# def torch_to_csr(mask_np):
#     """Convert to PyTorch CSR format on GPU."""
#     mask_tensor = torch.tensor(mask_np, dtype=torch.bool, device=device)
#     mask_float = mask_tensor.to(torch.float32)
#     csr = mask_float.to_sparse_csr()
#     return csr

# def scipy_to_csr(mask_np):
#     """Convert to SciPy CSR format."""
#     return sp.csr_matrix(mask_np.astype(np.float32))

# def compare_torch_scipy(torch_csr, scipy_csr):
#     """Compares PyTorch CSR and SciPy CSR matrices."""
#     return (
#         np.allclose(torch_csr.values().cpu().numpy(), scipy_csr.data)
#         and np.array_equal(torch_csr.col_indices().cpu().numpy(), scipy_csr.indices)
#         and np.array_equal(torch_csr.crow_indices().cpu().numpy(), scipy_csr.indptr)
#     )

# def compare_triton_scipy(triton_indptr, triton_indices, scipy_csr):
#     """Compares Triton CSR with SciPy CSR matrices."""
#     return (
#         np.array_equal(triton_indices.cpu().numpy(), scipy_csr.indices)
#         and np.array_equal(triton_indptr.cpu().numpy(), scipy_csr.indptr)
#     )

# def benchmark(sizes, sparsity_levels):
#     print(f"{'Size':>6} {'Sparsity':>10} {'Torch (ms)':>12} {'SciPy (ms)':>12} {'Triton (ms)':>13} {'Torch==SciPy':>14} {'Triton==SciPy':>15}")
    
#     for size in sizes:
#         for sparsity in sparsity_levels:
#             mask = generate_mask(size, sparsity)
#             # Torch
#             start = time.time()
#             torch_csr = torch_to_csr(mask)
#             torch_time = (time.time() - start) * 1000

#             # SciPy
#             start = time.time()
#             scipy_csr = scipy_to_csr(mask)
#             scipy_time = (time.time() - start) * 1000

#             # Triton
#             start = time.time()
#             triton_indptr, triton_indices = triton_to_csr(mask)
#             triton_time = (time.time() - start) * 1000

#             # Comparisons
#             torch_eq = compare_torch_scipy(torch_csr, scipy_csr)
#             triton_eq = compare_triton_scipy(triton_indptr, triton_indices, scipy_csr)

#             print(f"{size:>6} {sparsity:>10.2f} {torch_time:>12.2f} {scipy_time:>12.2f} {triton_time:>13.2f} {str(torch_eq):>14} {str(triton_eq):>15}")

# if __name__ == "__main__":
#     sizes = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 65536*2, 65536*4]
#     sparsity_levels = [0.25, 0.5, 0.75, 0.9, 0.95]
#     benchmark(sizes, sparsity_levels)
