#!/usr/bin/env python3
"""Generate PyTorch FP32 golden .bin files for the v2 Phase 2 model step.

Exports the initial weights, the input tokens, the loss and every parameter
gradient of one mean-cross-entropy step, so the C++ model can be loaded with
identical weights and compared term by term.

The reference mirrors src/llm_model.cu exactly:

    x = wte[tokens]
    per block:
        h1 = rmsnorm(x, gamma1)
        q,k,v = h1 @ Wq/Wk/Wv
        q,k -> (B, H, T, d_head), rope(q, k)
        probs = causal_softmax(q @ k^T / sqrt(d_head))
        x = x + merge(probs @ v) @ Wo
        h2 = rmsnorm(x, gamma2)
        x = x + (silu(h2 @ Wgate) * (h2 @ Wup)) @ Wdown
    logits = rmsnorm(x, gamma_final) @ wte^T
    loss   = mean cross-entropy

Weight and gradient layouts are stored row-major, matching the CUDA tensors:
weights are (in_features, out_features) and the embedding is (vocab, d_model).

Files under tests/data/v2_phase2/:
    wte.bin, gamma_final.bin
    gamma1_<l>.bin, gamma2_<l>.bin, wq_<l>.bin, wk_<l>.bin, wv_<l>.bin,
    wo_<l>.bin, wgate_<l>.bin, wup_<l>.bin, wdown_<l>.bin
    tokens.bin, targets.bin
    loss_ref.bin
    d_wte.bin, d_gamma_final.bin, d_*_<l>.bin   (gradients)
"""

import os
import shutil

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "tests", "data", "v2_phase2")
DATA_DIR = os.path.join(ROOT, "data")

SEED = 20261205
N_LAYERS = 6
D_MODEL = 384
N_HEADS = 6
D_FF = 1024
SEQ_LEN = 256
VOCAB = 50257
BATCH = 2
RMS_EPS = 1e-5
ROPE_BASE = 10000.0
INIT_SCALE = 0.02
NUM_TOKENS = BATCH * SEQ_LEN


def save(tensor: torch.Tensor, name: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    tensor.detach().contiguous().to(torch.float32).cpu().numpy().tofile(os.path.join(OUT_DIR, name))


def rmsnorm(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    var = x.pow(2).mean(-1, keepdim=True)
    return (x * torch.rsqrt(var + RMS_EPS)) * gamma


def rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """q, k are (B, H, T, d_head); cos, sin are (T, d_head/2)."""
    half = q.shape[-1] // 2

    def rot(t):
        x1, x2 = t[..., :half], t[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

    return rot(q), rot(k)


def main() -> None:
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR, exist_ok=True)

    dh = D_MODEL // N_HEADS

    # ---- weights ----
    wte = torch.randn(VOCAB, D_MODEL) * INIT_SCALE
    gamma_final = torch.ones(D_MODEL)

    layers = []
    for _ in range(N_LAYERS):
        layers.append({
            "gamma1": torch.ones(D_MODEL),
            "gamma2": torch.ones(D_MODEL),
            "wq": torch.randn(D_MODEL, D_MODEL) * INIT_SCALE,
            "wk": torch.randn(D_MODEL, D_MODEL) * INIT_SCALE,
            "wv": torch.randn(D_MODEL, D_MODEL) * INIT_SCALE,
            "wo": torch.randn(D_MODEL, D_MODEL) * INIT_SCALE,
            "wgate": torch.randn(D_MODEL, D_FF) * INIT_SCALE,
            "wup": torch.randn(D_MODEL, D_FF) * INIT_SCALE,
            "wdown": torch.randn(D_FF, D_MODEL) * INIT_SCALE,
        })

    save(wte, "wte.bin")
    save(gamma_final, "gamma_final.bin")
    for l, L in enumerate(layers):
        for key, t in L.items():
            save(t, f"{key}_{l}.bin")

    # ---- RoPE tables ----
    # frequencies are per-head: 10000^(-2j / d_head) for j < d_head/2
    inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
    angles = torch.outer(torch.arange(SEQ_LEN, dtype=torch.float32), inv_freq)
    cos, sin = torch.cos(angles), torch.sin(angles)
    save(cos, "cos.bin")
    save(sin, "sin.bin")

    # ---- tokens: real IDs from the TinyStories train split ----
    corpus = np.fromfile(os.path.join(DATA_DIR, "train.bin"), dtype=np.uint16)
    tokens = torch.from_numpy(corpus[:NUM_TOKENS].astype(np.int64))
    targets = torch.from_numpy(corpus[1:NUM_TOKENS + 1].astype(np.int64))
    save(tokens.to(torch.float32), "tokens.bin")
    save(targets.to(torch.float32), "targets.bin")

    # ---- forward / backward in float64 so the reference is the accurate value ----
    wte_g = wte.clone().requires_grad_(True)
    gf_g = gamma_final.clone().requires_grad_(True)
    lg = [{k: v.clone().requires_grad_(True) for k, v in L.items()} for L in layers]

    x = F.embedding(tokens.view(BATCH, SEQ_LEN), wte_g)  # (B, T, D)
    causal = torch.triu(torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool), diagonal=1)

    for l, L in enumerate(lg):
        h1 = rmsnorm(x, L["gamma1"])
        B, T, _ = h1.shape
        q = (h1 @ L["wq"]).view(B, T, N_HEADS, dh).transpose(1, 2)
        k = (h1 @ L["wk"]).view(B, T, N_HEADS, dh).transpose(1, 2)
        v = (h1 @ L["wv"]).view(B, T, N_HEADS, dh).transpose(1, 2)
        q, k = rope(q, k, cos, sin)

        scores = (q @ k.transpose(-1, -2)) / (dh ** 0.5)
        scores = scores.masked_fill(causal, float("-inf"))
        probs = torch.softmax(scores, dim=-1)

        attn = (probs @ v).transpose(1, 2).reshape(B, T, D_MODEL)
        if l == 0:
            save(attn.reshape(-1, D_MODEL), "attnbt_0_ref.bin")
        x = x + attn @ L["wo"]
        if l == 0:
            save(x.reshape(-1, D_MODEL), "x_attn_0_ref.bin")

        h2 = rmsnorm(x, L["gamma2"])
        gate, up = h2 @ L["wgate"], h2 @ L["wup"]
        act_ref = F.silu(gate) * up
        if l == 0:
            save(h2.reshape(-1, D_MODEL), "h2_0_ref.bin")
        x = x + act_ref @ L["wdown"]
        save(x.reshape(-1, D_MODEL), f"xout_{l}.bin")
        if l == 0:
            save(h1.reshape(-1, D_MODEL), "h1_0_ref.bin")
            save(q.reshape(-1, D_MODEL), "q_0_ref.bin")
            save(probs.reshape(-1, SEQ_LEN), "probs_0_ref.bin")
            save(gate.reshape(-1, D_FF), "gate_0_ref.bin")
            save(act_ref.reshape(-1, D_FF), "act_0_ref.bin")

    final_h = rmsnorm(x, gf_g)
    logits = final_h @ wte_g.t()  # (B, T, V), tied head
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1))
    loss.backward()

    save(final_h, "final_h_ref.bin")
    save(logits.reshape(-1, VOCAB), "logits_ref.bin")
    save(loss.reshape(1), "loss_ref.bin")
    save(wte_g.grad, "d_wte.bin")
    save(gf_g.grad, "d_gamma_final.bin")
    for l, L in enumerate(lg):
        for key, t in L.items():
            save(t.grad, f"d_{key}_{l}.bin")

    n_params = sum(p.numel() for p in
                   [wte_g, gf_g] + [t for L in lg for t in L.values()])
    print(f"Wrote golden files to {OUT_DIR}")
    print(f"  model params: {n_params:,} ({n_params / 1e6:.1f}M)")
    print(f"  batch={BATCH} seq={SEQ_LEN} vocab={VOCAB}")
    print(f"  loss_ref = {loss.item():.6f}")


if __name__ == "__main__":
    main()