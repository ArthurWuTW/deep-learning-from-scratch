#!/usr/bin/env python3
"""Generate PyTorch FP32 golden .bin files for Phase 2 transformer ops.

All files are raw little-endian FP32 under tests/data/phase2/<case>/.
Each case contains the op inputs plus forward-output and backward-gradient
references computed with PyTorch (autograd for the gradients).

Cases (odd / non-tile-aligned and aligned shapes):
  embedding_b4_t17_c97, embedding_b2_t32_c128
  layernorm_b4_t17_c97, layernorm_b2_t32_c128
  gelu_b4_t17_c97, gelu_b2_t32_c128
  headsplit_b3_t17_h6_d16, headsplit_b2_t32_h8_d16
  causalsoftmax_bh5_t17, causalsoftmax_bh4_t32
  softmaxce_b4_c65, softmaxce_b8_c128
"""

import os

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "tests", "data", "phase2")
SEED = 42
EPS = 1e-5


def save(tensor: torch.Tensor, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tensor.contiguous().cpu().float().numpy().tofile(path)


def case_dir(name: str) -> str:
    return os.path.join(OUT_DIR, name)


def gen_embedding(b: int, t: int, v: int, c: int) -> None:
    emb = torch.randn(v, c)
    pos = torch.randn(t, c)
    tok = torch.randint(0, v, (b, t))
    d_out = torch.randn(b, t, c) * 0.1
    out_ref = emb[tok] + pos
    d_emb_ref = torch.zeros(v, c).index_add_(0, tok.reshape(-1), d_out.reshape(-1, c))
    d_pos_ref = d_out.sum(0)
    d = case_dir(f"embedding_b{b}_t{t}_c{c}")
    save(emb, f"{d}/emb.bin")
    save(pos, f"{d}/pos.bin")
    save(tok, f"{d}/tok.bin")
    save(out_ref, f"{d}/out_ref.bin")
    save(d_out, f"{d}/d_out.bin")
    save(d_emb_ref, f"{d}/d_emb_ref.bin")
    save(d_pos_ref, f"{d}/d_pos_ref.bin")


def gen_layernorm(b: int, t: int, c: int) -> None:
    x = torch.randn(b, t, c)
    gamma = torch.randn(c)
    beta = torch.randn(c)
    d_y = torch.randn(b, t, c) * 0.1
    y_ref = F.layer_norm(x, (c,), gamma, beta, EPS)
    mean_ref = x.mean(-1)
    rstd_ref = (x.var(-1, unbiased=False) + EPS).rsqrt()
    x_req = x.clone().requires_grad_(True)
    g_req = gamma.clone().requires_grad_(True)
    b_req = beta.clone().requires_grad_(True)
    F.layer_norm(x_req, (c,), g_req, b_req, EPS).backward(d_y)
    d = case_dir(f"layernorm_b{b}_t{t}_c{c}")
    save(x, f"{d}/x.bin")
    save(gamma, f"{d}/gamma.bin")
    save(beta, f"{d}/beta.bin")
    save(y_ref, f"{d}/y_ref.bin")
    save(mean_ref, f"{d}/mean_ref.bin")
    save(rstd_ref, f"{d}/rstd_ref.bin")
    save(d_y, f"{d}/d_y.bin")
    save(x_req.grad, f"{d}/d_x_ref.bin")
    save(g_req.grad, f"{d}/d_gamma_ref.bin")
    save(b_req.grad, f"{d}/d_beta_ref.bin")


def gen_gelu(b: int, t: int, c: int) -> None:
    x = torch.randn(b, t, c) * 2.0
    d_y = torch.randn(b, t, c) * 0.1
    y_ref = F.gelu(x)
    x_req = x.clone().requires_grad_(True)
    F.gelu(x_req).backward(d_y)
    d = case_dir(f"gelu_b{b}_t{t}_c{c}")
    save(x, f"{d}/x.bin")
    save(y_ref, f"{d}/y_ref.bin")
    save(d_y, f"{d}/d_y.bin")
    save(x_req.grad, f"{d}/d_x_ref.bin")


def gen_headsplit(b: int, t: int, h: int, d_head: int) -> None:
    x = torch.randn(b, t, h * d_head)
    d_out = torch.randn(b * h, t, d_head) * 0.1
    out_ref = x.reshape(b, t, h, d_head).transpose(1, 2).reshape(b * h, t, d_head)
    d_in_ref = d_out.reshape(b, h, t, d_head).transpose(1, 2).reshape(b, t, h * d_head)
    d = case_dir(f"headsplit_b{b}_t{t}_h{h}_d{d_head}")
    save(x, f"{d}/in.bin")
    save(out_ref, f"{d}/out_ref.bin")
    save(d_out, f"{d}/d_out.bin")
    save(d_in_ref, f"{d}/d_in_ref.bin")


def gen_causalsoftmax(bh: int, t: int) -> None:
    scores = torch.randn(bh, t, t) * 2.0
    d_probs = torch.randn(bh, t, t) * 0.1
    mask = torch.tril(torch.ones(t, t, dtype=torch.bool))
    probs_ref = scores.masked_fill(~mask, float("-inf")).softmax(-1)
    scores_req = scores.clone().requires_grad_(True)
    scores_req.masked_fill(~mask, float("-inf")).softmax(-1).backward(d_probs)
    d = case_dir(f"causalsoftmax_bh{bh}_t{t}")
    save(scores, f"{d}/scores.bin")
    save(probs_ref, f"{d}/probs_ref.bin")
    save(d_probs, f"{d}/d_probs.bin")
    save(scores_req.grad, f"{d}/d_scores_ref.bin")


def gen_softmaxce(b: int, c: int) -> None:
    z = torch.randn(b, c) * 2.0
    y = torch.randint(0, c, (b,))
    p_ref = z.softmax(-1)
    loss_ref = F.cross_entropy(z, y, reduction="mean")
    z_req = z.clone().requires_grad_(True)
    F.cross_entropy(z_req, y, reduction="mean").backward()
    d = case_dir(f"softmaxce_b{b}_c{c}")
    save(z, f"{d}/z.bin")
    save(y, f"{d}/y.bin")
    save(p_ref, f"{d}/p_ref.bin")
    save(loss_ref.reshape(1), f"{d}/loss_ref.bin")
    save(z_req.grad, f"{d}/d_z_ref.bin")


def main() -> None:
    torch.manual_seed(SEED)
    gen_embedding(4, 17, 65, 97)
    gen_embedding(2, 32, 65, 128)
    gen_layernorm(4, 17, 97)
    gen_layernorm(2, 32, 128)
    gen_gelu(4, 17, 97)
    gen_gelu(2, 32, 128)
    gen_headsplit(3, 17, 6, 16)
    gen_headsplit(2, 32, 8, 16)
    gen_causalsoftmax(5, 17)
    gen_causalsoftmax(4, 32)
    gen_softmaxce(4, 65)
    gen_softmaxce(8, 128)
    n_files = sum(len(files) for _, _, files in os.walk(OUT_DIR))
    print(f"Wrote {n_files} golden .bin files to {OUT_DIR}")
    print("12 cases: embedding x2, layernorm x2, gelu x2, headsplit x2,")
    print("         causalsoftmax x2, softmaxce x2")


if __name__ == "__main__":
    main()
