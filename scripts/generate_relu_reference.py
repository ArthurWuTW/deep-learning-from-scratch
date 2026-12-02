#!/usr/bin/env python3
"""Generate FP32 little-endian .bin golden references for test_relu.

For each (rows, cols) case, exports:
  z, da             -- input / upstream gradient
  a_ref, dz_ref     -- PyTorch FP32 references
"""

from pathlib import Path

import torch

# (rows, cols) -- must match kCases in src/test_relu.cpp.
# First case is MNIST scale; second covers non-tile-aligned (odd) dimensions.
SHAPES = [(64, 256), (65, 257)]
OUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "data" / "relu"


def save_fp32_le(tensor: torch.Tensor, path: Path) -> None:
    tensor.contiguous().cpu().numpy().astype("<f4").tofile(path)


def main() -> None:
    for rows, cols in SHAPES:
        torch.manual_seed(0)
        z = torch.randn(rows, cols, dtype=torch.float32)
        da = torch.randn(rows, cols, dtype=torch.float32)

        a_ref = torch.relu(z)
        dz_ref = torch.where(z > 0, da, torch.zeros_like(da))

        case_dir = OUT_DIR / f"r{rows}_c{cols}"
        case_dir.mkdir(parents=True, exist_ok=True)
        save_fp32_le(z, case_dir / "z.bin")
        save_fp32_le(da, case_dir / "da.bin")
        save_fp32_le(a_ref, case_dir / "a_ref.bin")
        save_fp32_le(dz_ref, case_dir / "dz_ref.bin")
        print(f"wrote {case_dir}")


if __name__ == "__main__":
    main()
