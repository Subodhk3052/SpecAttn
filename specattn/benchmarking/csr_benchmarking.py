import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse.csgraph import csgraph_from_masked
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def generate_mask(size, sparsity):
    """Generates a boolean mask of shape (size, size) with given sparsity."""
    total = size * size
    num_zeros = int(total * sparsity)
    num_ones = total - num_zeros
    flat = np.array([1] * num_ones + [0] * num_zeros, dtype=bool)
    np.random.shuffle(flat)
    return flat.reshape(size, size)

def torch_to_csr(mask_np):
    """Convert to PyTorch CSR format on GPU."""
    mask_tensor = torch.tensor(mask_np, dtype=torch.bool, device=device)
    mask_float = mask_tensor.to(torch.float32)
    csr = mask_float.to_sparse_csr()
    return csr

def scipy_to_csr(mask_np):
    """Convert to SciPy CSR format."""
    return sp.csr_matrix(mask_np.astype(np.float32))

def csgraph_from_mask(mask_np):
    """Use csgraph_from_masked to convert mask to a CSR graph."""
    masked = np.ma.masked_array(np.ones_like(mask_np, dtype=np.float32), mask=~mask_np)
    return csgraph_from_masked(masked)

def compare_torch_scipy(torch_csr, scipy_csr):
    """Compares PyTorch CSR and SciPy CSR matrices."""
    return (
        np.allclose(torch_csr.values().cpu().numpy(), scipy_csr.data)
        and np.array_equal(torch_csr.col_indices().cpu().numpy(), scipy_csr.indices)
        and np.array_equal(torch_csr.crow_indices().cpu().numpy(), scipy_csr.indptr)
    )

def compare_scipy_graph(scipy_csr, graph_csr):
    """Compares SciPy CSR with csgraph_from_masked result."""
    return (
        np.allclose(scipy_csr.data, graph_csr.data)
        and np.array_equal(scipy_csr.indices, graph_csr.indices)
        and np.array_equal(scipy_csr.indptr, graph_csr.indptr)
    )

def benchmark(sizes, sparsity_levels):
    print(f"{'Size':>6} {'Sparsity':>10} {'Torch (ms)':>12} {'SciPy (ms)':>12} {'Graph (ms)':>12} {'Torch==SciPy':>14} {'SciPy==Graph':>16}")
    for size in sizes:
        for sparsity in sparsity_levels:
            mask = generate_mask(size, sparsity)

            # Torch
            start = time.time()
            torch_csr = torch_to_csr(mask)
            torch_time = (time.time() - start) * 1000

            # SciPy
            start = time.time()
            scipy_csr = scipy_to_csr(mask)
            scipy_time = (time.time() - start) * 1000

            # csgraph_from_masked
            start = time.time()
            graph_csr = csgraph_from_mask(mask)
            graph_time = (time.time() - start) * 1000

            # Comparison
            torch_eq = compare_torch_scipy(torch_csr, scipy_csr)
            graph_eq = compare_scipy_graph(scipy_csr, graph_csr)

            print(f"{size:>6} {sparsity:>10.2f} {torch_time:>12.2f} {scipy_time:>12.2f} {graph_time:>12.2f} {str(torch_eq):>14} {str(graph_eq):>16}")

if __name__ == "__main__":
    sizes = [128, 256, 512, 1024, 2048, 4096]
    sparsity_levels = [0.5, 0.75, 0.9, 0.95]
    benchmark(sizes, sparsity_levels)
