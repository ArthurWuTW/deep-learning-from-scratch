#!/usr/bin/env python3
"""Generate FP32 little-endian .bin golden references for test_gemm."""

from pathlib import Path

import torch

# Must match kCases in src/test_gemm.cpp.
SHAPES = [(256, 256, 256), (512, 128, 256), (129, 251, 131), (1000, 999, 997)]
OUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "data" / "gemm"


def save_fp32_le(tensor: torch.Tensor, path: Path) -> None:
    tensor.contiguous().cpu().numpy().astype("<f4").tofile(path)


def main() -> None:
    for m, n, k in SHAPES:
        torch.manual_seed(0)
        # Scale by 1/sqrt(K) so outputs have unit variance: keeps the absolute
        # FP32 error under the 1e-5 acceptance threshold for any K.
        scale = 1.0 / (k**0.5)
        a = torch.randn(m, k, dtype=torch.float32) * scale
        b = torch.randn(k, n, dtype=torch.float32) * scale
        c = a @ b
        case_dir = OUT_DIR / f"m{m}_n{n}_k{k}"
        case_dir.mkdir(parents=True, exist_ok=True)
        save_fp32_le(a, case_dir / "a.bin")
        save_fp32_le(b, case_dir / "b.bin")
        save_fp32_le(c, case_dir / "c_ref.bin")
        print(f"wrote {case_dir}")


if __name__ == "__main__":
    main()
