"""benchmark_sparse_attention.py
A reproducible GPU‑first benchmarking script comparing FlashInfer's block‑sparse
FlashAttention implementation to a naïve dense PyTorch reference **with automatic
GPU detection and correctness checks enabled by default**.

Key Features
------------
* **Automatic device selection** – runs on the first CUDA GPU if available, or
  user‑specified device via `--device`. FlashInfer benchmarks are skipped with a
  clear message if CUDA is absent.
* **Block size sweep** – any list of square block sizes `n × n`.
* **Mask sparsity sweep** – arbitrary sparsity levels (fraction of *zero* blocks).
* **Sequence lengths / heads / head‑dim** – fully configurable.
* **Robust correctness test** – every configuration asserts FlashInfer output ≈
  naïve output (‖·‖ ≤ 1e‑1 relative & absolute).
* **GPU timing** – median of repeated runs via `torch.cuda.Event`.
* **Results** – `results.csv` + `runtime_vs_sparsity.png` in `--outdir`.

Quick start
-----------
```bash
pip install flashinfer torch matplotlib pandas seaborn
python benchmark_sparse_attention.py --block-sizes 1 2 4 8 16 --sparsities 0.1 0.3 0.5 0.8 0.9
```
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import List, Dict, Tuple

import torch
import pandas as pd
import matplotlib.pyplot as plt

try:
    import flashinfer  # type: ignore
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "flashinfer package not found. Install with `pip install flashinfer` and ensure CUDA is available.") from e

################################################################################
# Helpers                                                                       #
################################################################################

def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def generate_random_block_mask(
    M: int,
    N: int,
    R: int,
    C: int,
    sparsity: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return boolean mask plus BSR (indptr, indices) for given sparsity."""
    MB = ceil_div(M, R)
    NB = ceil_div(N, C)
    total_blocks = MB * NB
    nnz_blocks = max(1, int(total_blocks * (1 - sparsity)))

    chosen = random.sample(range(total_blocks), nnz_blocks)
    chosen.sort()

    rows: Dict[int, List[int]] = {r: [] for r in range(MB)}
    for bid in chosen:
        row, col = divmod(bid, NB)
        rows[row].append(col)

    indptr, indices = [0], []
    for r in range(MB):
        cols = sorted(rows[r])
        indices.extend(cols)
        indptr.append(len(indices))

    indptr = torch.tensor(indptr, dtype=torch.int32, device=device)
    indices = torch.tensor(indices, dtype=torch.int32, device=device)

    mask = torch.zeros((M, N), dtype=torch.bool, device=device)
    for r in range(MB):
        for c in rows[r]:
            mask[r * R : min((r + 1) * R, M), c * C : min((c + 1) * C, N)] = True

    return mask, indptr, indices


def naive_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    head_dim = q.size(-1)
    logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    breakpoint()
    logits = logits.masked_fill(~mask.unsqueeze(1), float("-inf"))
    weights = torch.softmax(logits, dim=-1, dtype=torch.float16)
    return torch.matmul(weights, v)


def time_cuda(fn, repeats: int = 5) -> float:
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]

################################################################################
# Benchmark core                                                                 #
################################################################################

def run_case(
    M: int,
    N: int,
    R: int,
    sparsity: float,
    heads: int,
    head_dim: int,
    device: torch.device,
    repeats: int,
) -> Dict:

    torch.manual_seed(0)
    mask, indptr, indices = generate_random_block_mask(M, N, R, R, sparsity, device)

    q = torch.randn((M, heads, head_dim), dtype=torch.float16, device=device)
    k = torch.randn((N, heads, head_dim), dtype=torch.float16, device=device)
    v = torch.randn((N, heads, head_dim), dtype=torch.float16, device=device)

    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    bsr = flashinfer.BlockSparseAttentionWrapper(workspace)
    bsr.plan(indptr, indices, M, N, R, R, heads, heads, head_dim)

    flash_time = time_cuda(lambda: bsr.run(q, k, v), repeats)
    naive_time = time_cuda(lambda: naive_attention(q, k, v, mask), repeats)

    # single correctness check (outside timing)
    out_flash = bsr.run(q, k, v)
    out_naive = naive_attention(q, k, v, mask)
    assert torch.allclose(out_flash, out_naive, atol=1e-1, rtol=1e-1), "Mismatch between FlashInfer and naïve!"

    return {
        "block_size": R,
        "sparsity": sparsity,
        "flashinfer_ms": flash_time,
        "naive_ms": naive_time,
    }

################################################################################
# Plotting                                                                       #
################################################################################

def plot(df: pd.DataFrame, path: Path) -> None:
    plt.figure(figsize=(10, 6))
    block_sizes = sorted(df.block_size.unique())
    for i, R in enumerate(block_sizes, 1):
        ax = plt.subplot(1, len(block_sizes), i)
        sub = df[df.block_size == R].sort_values("sparsity")
        ax.plot(sub.sparsity, sub.flashinfer_ms, marker="o", label="FlashInfer")
        ax.plot(sub.sparsity, sub.naive_ms, marker="o", label="Naïve")
        ax.set_title(f"Block {R}×{R}")
        ax.set_xlabel("Mask sparsity (zero fraction)")
        ax.set_ylabel("Runtime (ms)")
        ax.invert_xaxis()
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

################################################################################
# CLI                                                                            #
################################################################################

def main():  # pragma: no cover
    parser = argparse.ArgumentParser(description="FlashInfer vs naïve sparse‑attention benchmark")
    parser.add_argument("--M", type=int, default=4096)
    parser.add_argument("--N", type=int, default=4096)
    parser.add_argument("--block-sizes", nargs="*", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--sparsities", nargs="*", type=float, default=[0.1, 0.3, 0.5, 0.8, 0.9])
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto", help="e.g. cuda:0, cpu, or 'auto'")
    parser.add_argument("--outdir", type=Path, default=Path("bench_results"))
    args = parser.parse_args()

    # Device resolution
    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("CUDA GPU not available – FlashInfer requires CUDA for attention kernels.")

    args.outdir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    for R in args.block_sizes:
        for sparsity in args.sparsities:
            print(f"→ R={R} sparsity={sparsity:.2f} on {device}")
            rows.append(
                run_case(
                    args.M,
                    args.N,
                    R,
                    sparsity,
                    args.heads,
                    args.head_dim,
                    device,
                    args.repeats,
                )
            )

    df = pd.DataFrame(rows)
    csv_path = args.outdir / "results.csv"
    df.to_csv(csv_path, index=False)
    print(f"✓ CSV written: {csv_path}")

    plot_path = args.outdir / "runtime_vs_sparsity.png"
    plot(df, plot_path)
    print(f"✓ Plot saved: {plot_path}")


if __name__ == "__main__":
    main()
