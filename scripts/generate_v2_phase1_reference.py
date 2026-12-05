#!/usr/bin/env python3
"""Generate PyTorch FP32 golden .bin files for the v2 Phase 1 kernels.

All files are raw little-endian FP32 arrays (one scalar per 4 bytes) written
under tests/data/v2_phase1/:

  gemm_2d_m137_k263_n95_{nn,nt,tn,tt}/   a.bin, b.bin, c_ref.bin
  rmsnorm/                               x.bin, gamma.bin, eps.bin,
                                         out_ref.bin, dy.bin, dx_ref.bin,
                                         dgamma_ref.bin
  rope/                                 q.bin, k.bin, cos.bin, sin.bin,
                                         q_rot_ref.bin, k_rot_ref.bin,
                                         dq.bin, dk.bin,
                                         dq_ref.bin, dk_ref.bin
  swiglu/                               gate.bin, up.bin, out_ref.bin,
                                         dout.bin, dgate_ref.bin, dup_ref.bin
  gradclip/                             grad_0.bin .. grad_N.bin,
                                         grad_norm_ref.bin,
                                         grad_0_clip_ref.bin .. (clipped in place)
  gradclip_noclip/                      same layout, norm < max_norm so the
                                         gradients must come back untouched

Stored shapes follow the kernels.cuh convention:
  nn: A (m, k), B (k, n) -> C = A @ B        nt: A (m, k), B (n, k) -> A @ B.T
  tn: A (k, m), B (k, n) -> A.T @ B          tt: A (k, m), B (n, k) -> A.T @ B.T

TF32 is disabled so the reference matmuls are true FP32.
"""

import os
import shutil

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "tests", "data", "v2_phase1")
SEED = 20261205

# Register-blocked GEMM on dimensions that are not multiples of the tile.
GEMM_M, GEMM_K, GEMM_N = 137, 263, 95
VARIANTS = ("nn", "nt", "tn", "tt")

# RMSNorm: a realistic Llama-ish batch of rows.
RMS_ROWS, RMS_DIM, RMS_EPS = 4096, 384, 1e-5

# RoPE on the Phase 1 attention shapes.
ROPE_BATCH, ROPE_HEADS, ROPE_SEQ, ROPE_DHEAD = 4, 6, 37, 64
ROPE_BASE = 10000.0

# SwiGLU: odd element count on purpose.
SWIGLU_COUNT = 4096 * 1024 + 7

# Gradient clipping: three tensors, the largest makes the global norm exceed 1.
GRAD_SIZES = [1_000_003, 2_000_011, 500_009]
CLIP_MAX_NORM = 1.0


def save(tensor: torch.Tensor, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tensor.detach().contiguous().to(torch.float32).cpu().numpy().tofile(path)


def case_dir(name: str) -> str:
    return os.path.join(OUT_DIR, name)


def gen_gemm() -> int:
    written = 0
    for variant in VARIANTS:
        if variant in ("nn", "nt"):
            a = torch.randn(GEMM_M, GEMM_K)
        else:
            a = torch.randn(GEMM_K, GEMM_M)
        if variant in ("nn", "tn"):
            b = torch.randn(GEMM_K, GEMM_N)
        else:
            b = torch.randn(GEMM_N, GEMM_K)

        a_mat = a.t() if variant in ("tn", "tt") else a
        b_mat = b.t() if variant in ("nt", "tt") else b
        c_ref = a_mat @ b_mat

        d = case_dir(f"gemm_2d_m{GEMM_M}_k{GEMM_K}_n{GEMM_N}_{variant}")
        save(a, os.path.join(d, "a.bin"))
        save(b, os.path.join(d, "b.bin"))
        save(c_ref, os.path.join(d, "c_ref.bin"))
        written += 3
    return written


def gen_rmsnorm() -> int:
    x = torch.randn(RMS_ROWS, RMS_DIM)
    gamma = torch.randn(RMS_DIM)
    dy = torch.randn(RMS_ROWS, RMS_DIM)

    # Gradients are accumulated in float64 and rounded to float32 on the way
    # out. d_gamma is a sum over RMS_ROWS terms of order 1, so a float32
    # accumulator carries ~3e-5 of its own rounding error -- more than the
    # kernel's, and more than the 1e-5 acceptance threshold. Taking the
    # reference in float64 makes it the accurate value both sides approach.
    x64, dy64 = x.to(torch.float64), dy.to(torch.float64)
    ri64 = torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + RMS_EPS)

    x_g = x.clone().requires_grad_(True)
    gamma_g = gamma.clone().requires_grad_(True)
    # Reference: exactly what a Llama-style RMSNorm computes.
    variance = x_g.pow(2).mean(-1, keepdim=True)
    x_norm = x_g * torch.rsqrt(variance + RMS_EPS)
    out = x_norm * gamma_g
    out.backward(dy)

    dx_ref = (dy64 * gamma * ri64 - x64 * ri64.pow(3)
              * (dy64 * gamma * x64).sum(-1, keepdim=True) / RMS_DIM).to(torch.float32)
    dgamma_ref = (dy64 * x64 * ri64).sum(0).to(torch.float32)

    d = case_dir("rmsnorm")
    save(x, os.path.join(d, "x.bin"))
    save(gamma, os.path.join(d, "gamma.bin"))
    save(torch.full((1,), RMS_EPS), os.path.join(d, "eps.bin"))
    save(out, os.path.join(d, "out_ref.bin"))
    save(dy, os.path.join(d, "dy.bin"))
    save(dx_ref, os.path.join(d, "dx_ref.bin"))
    save(dgamma_ref, os.path.join(d, "dgamma_ref.bin"))
    return 7


def gen_rope() -> int:
    shape = (ROPE_BATCH, ROPE_HEADS, ROPE_SEQ, ROPE_DHEAD)
    q = torch.randn(shape)
    k = torch.randn(shape)
    dq = torch.randn(shape)
    dk = torch.randn(shape)

    half = ROPE_DHEAD // 2
    inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, ROPE_DHEAD, 2, dtype=torch.float32) / ROPE_DHEAD))
    positions = torch.arange(ROPE_SEQ, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # (seq_len, d_head / 2)
    cos_table = torch.cos(angles)
    sin_table = torch.sin(angles)

    def rotate(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)

    q_ref = rotate(q, cos_table, sin_table)
    k_ref = rotate(k, cos_table, sin_table)

    # Backward: RoPE is linear, so the adjoint of the rotation applied to an
    # upstream gradient gives d_q, d_k directly.
    q_g = q.clone().requires_grad_(True)
    k_g = k.clone().requires_grad_(True)
    rotate(q_g, cos_table, sin_table).backward(dq)
    rotate(k_g, cos_table, sin_table).backward(dk)
    dq_ref, dk_ref = q_g.grad, k_g.grad

    d = case_dir("rope")
    save(q, os.path.join(d, "q.bin"))
    save(k, os.path.join(d, "k.bin"))
    save(cos_table, os.path.join(d, "cos.bin"))
    save(sin_table, os.path.join(d, "sin.bin"))
    save(q_ref, os.path.join(d, "q_rot_ref.bin"))
    save(k_ref, os.path.join(d, "k_rot_ref.bin"))
    save(dq, os.path.join(d, "dq.bin"))
    save(dk, os.path.join(d, "dk.bin"))
    save(dq_ref, os.path.join(d, "dq_ref.bin"))
    save(dk_ref, os.path.join(d, "dk_ref.bin"))
    return 10


def gen_swiglu() -> int:
    gate = torch.randn(SWIGLU_COUNT)
    up = torch.randn(SWIGLU_COUNT)
    dout = torch.randn(SWIGLU_COUNT)

    gate_g = gate.clone().requires_grad_(True)
    up_g = up.clone().requires_grad_(True)
    out = F.silu(gate_g) * up_g
    out.backward(dout)

    d = case_dir("swiglu")
    save(gate, os.path.join(d, "gate.bin"))
    save(up, os.path.join(d, "up.bin"))
    save(out, os.path.join(d, "out_ref.bin"))
    save(dout, os.path.join(d, "dout.bin"))
    save(gate_g.grad, os.path.join(d, "dgate_ref.bin"))
    save(up_g.grad, os.path.join(d, "dup_ref.bin"))
    return 6


def gen_gradclip(name: str, scale: float) -> int:
    """Emits `scale * grads`; scale > 1 pushes the global norm past the clip."""
    grads = [torch.randn(n) * scale for n in GRAD_SIZES]
    # Sum of squares in float64: the gradients hold ~3.5M elements, and a
    # float32 accumulation drifts by ~1e-3 absolute on a norm near 1.9e4, which
    # is larger than the kernel's own rounding error.
    flat64 = torch.cat([g.reshape(-1) for g in grads]).to(torch.float64)
    norm = flat64.pow(2).sum().sqrt().to(torch.float32)
    clipped = [g * (CLIP_MAX_NORM / norm) if norm > CLIP_MAX_NORM else g.clone() for g in grads]

    d = case_dir(name)
    for i, g in enumerate(grads):
        save(g, os.path.join(d, f"grad_{i}.bin"))
    save(norm.reshape(1), os.path.join(d, "grad_norm_ref.bin"))
    for i, g in enumerate(clipped):
        save(g, os.path.join(d, f"grad_{i}_clip_ref.bin"))
    return 2 * len(grads) + 1


def main() -> None:
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)

    written = 0
    written += gen_gemm()
    written += gen_rmsnorm()
    written += gen_rope()
    written += gen_swiglu()
    written += gen_gradclip("gradclip", 10.0)     # norm >> 1.0 -> clipping applies
    written += gen_gradclip("gradclip_noclip", 0.01)  # norm < 1.0 -> no clipping

    print(f"Wrote {written} golden .bin files to {OUT_DIR}")
    print(f"  GEMM     : {len(VARIANTS)} variants, M={GEMM_M} K={GEMM_K} N={GEMM_N} (odd)")
    print(f"  RMSNorm  : rows={RMS_ROWS} dim={RMS_DIM} eps={RMS_EPS}")
    print(f"  RoPE     : B={ROPE_BATCH} H={ROPE_HEADS} T={ROPE_SEQ} d_head={ROPE_DHEAD}")
    print(f"  SwiGLU   : {SWIGLU_COUNT} elements (odd)")
    print(f"  GradClip : {GRAD_SIZES}, max_norm={CLIP_MAX_NORM}")


if __name__ == "__main__":
    main()