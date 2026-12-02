#!/usr/bin/env python3
"""Generate FP32 little-endian .bin golden references for test_linear_layer.

For each (batch, in_features, out_features) case, exports:
  x, w, b, dy            -- inputs / parameters / upstream gradient
  y_ref, dx_ref, dw_ref, db_ref -- PyTorch FP32 references
"""

from pathlib import Path

import torch

# (batch, in_features, out_features) -- must match kCases in src/test_linear_layer.cpp.
# First case is MNIST scale; second covers non-tile-aligned (odd) dimensions.
SHAPES = [(64, 784, 256), (65, 785, 257)]
OUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "data" / "linear_layer"


def save_fp32_le(tensor: torch.Tensor, path: Path) -> None:
    tensor.contiguous().cpu().numpy().astype("<f4").tofile(path)


def main() -> None:
    for batch, d_in, d_out in SHAPES:
        torch.manual_seed(0)
        # Scale w by 1/sqrt(d_in) so Y has unit variance, and dy by
        # 1/sqrt(batch) so dW has unit variance: keeps the absolute FP32
        # error under the 1e-5 acceptance threshold.
        x = torch.randn(batch, d_in, dtype=torch.float32)
        w = torch.randn(d_in, d_out, dtype=torch.float32) / (d_in**0.5)
        b = torch.randn(d_out, dtype=torch.float32) / (d_in**0.5)
        dy = torch.randn(batch, d_out, dtype=torch.float32) / (batch**0.5)

        y = x @ w + b
        dx = dy @ w.t()
        dw = x.t() @ dy
        db = dy.sum(dim=0)

        case_dir = OUT_DIR / f"b{batch}_in{d_in}_out{d_out}"
        case_dir.mkdir(parents=True, exist_ok=True)
        save_fp32_le(x, case_dir / "x.bin")
        save_fp32_le(w, case_dir / "w.bin")
        save_fp32_le(b, case_dir / "b.bin")
        save_fp32_le(dy, case_dir / "dy.bin")
        save_fp32_le(y, case_dir / "y_ref.bin")
        save_fp32_le(dx, case_dir / "dx_ref.bin")
        save_fp32_le(dw, case_dir / "dw_ref.bin")
        save_fp32_le(db, case_dir / "db_ref.bin")
        print(f"wrote {case_dir}")


if __name__ == "__main__":
    main()
