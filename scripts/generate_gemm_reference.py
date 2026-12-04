#!/usr/bin/env python3
"""Generate PyTorch FP32 golden .bin files for Phase 1 GEMM verification.

All files are raw little-endian FP32. Layout under tests/data/phase1/:

  gemm_2d_m{m}_k{k}_n{n}_{variant}/        a.bin, b.bin, c_ref.bin
  gemm_batched_b{b}_m{m}_k{k}_n{n}_{variant}/  a.bin, b.bin, c_ref.bin

variant in {nn, nt, tn, tt} (stored shapes):
  nn: A (m, k),  B (k, n)  -> C = A @ B
  nt: A (m, k),  B (n, k)  -> C = A @ B.T
  tn: A (k, m),  B (k, n)  -> C = A.T @ B
  tt: A (k, m),  B (n, k)  -> C = A.T @ B.T

Shapes include non-tile-aligned (odd) and tile-aligned (multiple of 16)
dimensions, for both 2D GEMM and 3D batched GEMM.
"""

import os

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "tests", "data", "phase1")
SEED = 42

# (m, k, n): odd (non-tile-aligned) and aligned (multiple of 16)
CASES_2D = [(37, 53, 29), (64, 48, 32)]
# (batch, m, k, n)
CASES_BATCHED = [(7, 37, 53, 29), (4, 32, 48, 16)]
VARIANTS = ("nn", "nt", "tn", "tt")


def save(tensor: torch.Tensor, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tensor.contiguous().cpu().numpy().tofile(path)


def make_2d(m: int, k: int, n: int, variant: str):
    if variant in ("nn", "nt"):
        a = torch.randn(m, k)
    else:
        a = torch.randn(k, m)
    if variant in ("nn", "tn"):
        b = torch.randn(k, n)
    else:
        b = torch.randn(n, k)
    a_mat = a.t() if variant in ("tn", "tt") else a
    b_mat = b.t() if variant in ("nt", "tt") else b
    return a, b, a_mat @ b_mat


def make_batched(batch: int, m: int, k: int, n: int, variant: str):
    if variant in ("nn", "nt"):
        a = torch.randn(batch, m, k)
    else:
        a = torch.randn(batch, k, m)
    if variant in ("nn", "tn"):
        b = torch.randn(batch, k, n)
    else:
        b = torch.randn(batch, n, k)
    a_mat = a.transpose(1, 2) if variant in ("tn", "tt") else a
    b_mat = b.transpose(1, 2) if variant in ("nt", "tt") else b
    return a, b, torch.matmul(a_mat, b_mat)


def main() -> None:
    torch.manual_seed(SEED)
    written = 0

    for m, k, n in CASES_2D:
        for variant in VARIANTS:
            a, b, c = make_2d(m, k, n, variant)
            d = os.path.join(OUT_DIR, f"gemm_2d_m{m}_k{k}_n{n}_{variant}")
            save(a, os.path.join(d, "a.bin"))
            save(b, os.path.join(d, "b.bin"))
            save(c, os.path.join(d, "c_ref.bin"))
            written += 3

    for batch, m, k, n in CASES_BATCHED:
        for variant in VARIANTS:
            a, b, c = make_batched(batch, m, k, n, variant)
            d = os.path.join(OUT_DIR, f"gemm_batched_b{batch}_m{m}_k{k}_n{n}_{variant}")
            save(a, os.path.join(d, "a.bin"))
            save(b, os.path.join(d, "b.bin"))
            save(c, os.path.join(d, "c_ref.bin"))
            written += 3

    print(f"Wrote {written} golden .bin files to {OUT_DIR}")
    print(f"2D cases:      {len(CASES_2D)} shapes x {len(VARIANTS)} variants")
    print(f"Batched cases: {len(CASES_BATCHED)} shapes x {len(VARIANTS)} variants")


if __name__ == "__main__":
    main()
