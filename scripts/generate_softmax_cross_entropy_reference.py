#!/usr/bin/env python3
"""Generate FP32 little-endian .bin golden references for test_softmax_cross_entropy.

For each (batch, classes) case, exports:
  z, y              -- logits / integer labels (stored as FP32)
  p_ref, loss_ref, dz_ref -- PyTorch FP32 references
"""

from pathlib import Path

import torch
import torch.nn.functional as F

# (batch, classes) -- must match kCases in src/test_softmax_cross_entropy.cpp.
# z is scaled by 50 so that exp(z) overflows FP32 without the max shift.
SHAPES = [(64, 10), (65, 11)]
OUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "data" / "softmax_cross_entropy"


def save_fp32_le(tensor: torch.Tensor, path: Path) -> None:
    tensor.contiguous().cpu().numpy().astype("<f4").tofile(path)


def main() -> None:
    for batch, classes in SHAPES:
        torch.manual_seed(0)
        z = torch.randn(batch, classes, dtype=torch.float32) * 50.0
        y = torch.randint(0, classes, (batch,))

        p_ref = torch.softmax(z, dim=1)
        loss_ref = F.cross_entropy(z, y)  # mean reduction
        onehot = torch.zeros_like(z).scatter_(1, y.view(-1, 1), 1.0)
        dz_ref = (p_ref - onehot) / batch

        case_dir = OUT_DIR / f"b{batch}_c{classes}"
        case_dir.mkdir(parents=True, exist_ok=True)
        save_fp32_le(z, case_dir / "z.bin")
        save_fp32_le(y.float(), case_dir / "y.bin")
        save_fp32_le(p_ref, case_dir / "p_ref.bin")
        save_fp32_le(loss_ref.view(1, 1), case_dir / "loss_ref.bin")
        save_fp32_le(dz_ref, case_dir / "dz_ref.bin")
        print(f"wrote {case_dir}")


if __name__ == "__main__":
    main()
