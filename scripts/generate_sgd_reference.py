#!/usr/bin/env python3
"""Generate FP32 little-endian .bin golden references for test_sgd.

For each dim case, exports:
  w0, dw            -- initial parameter / gradient
  w1_ref, w2_ref, w3_ref       -- plain SGD (lr=0.01) after 1..3 steps
  w1_mom_ref, w2_mom_ref, w3_mom_ref -- SGD (lr=0.01, momentum=0.9) after 1..3 steps
"""

from pathlib import Path

import torch

# (dim,) -- must match kCases in src/test_sgd.cpp.
# Second case covers a non-tile-aligned (odd) dimension.
DIMS = [256, 257]
LR = 0.01
MOMENTUM = 0.9
STEPS = 3
OUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "data" / "sgd"


def save_fp32_le(tensor: torch.Tensor, path: Path) -> None:
    tensor.contiguous().cpu().numpy().astype("<f4").tofile(path)


def main() -> None:
    for dim in DIMS:
        torch.manual_seed(0)
        w0 = torch.randn(dim, dtype=torch.float32)
        dw = torch.randn(dim, dtype=torch.float32)

        w_plain = w0.clone()
        plain_refs = []
        for _ in range(STEPS):
            w_plain -= LR * dw
            plain_refs.append(w_plain.clone())

        w_mom = w0.clone()
        v = torch.zeros_like(w_mom)
        mom_refs = []
        for _ in range(STEPS):
            v = MOMENTUM * v + dw
            w_mom -= LR * v
            mom_refs.append(w_mom.clone())

        case_dir = OUT_DIR / f"d{dim}"
        case_dir.mkdir(parents=True, exist_ok=True)
        save_fp32_le(w0, case_dir / "w0.bin")
        save_fp32_le(dw, case_dir / "dw.bin")
        for i, ref in enumerate(plain_refs, start=1):
            save_fp32_le(ref, case_dir / f"w{i}_ref.bin")
        for i, ref in enumerate(mom_refs, start=1):
            save_fp32_le(ref, case_dir / f"w{i}_mom_ref.bin")
        print(f"wrote {case_dir}")


if __name__ == "__main__":
    main()
