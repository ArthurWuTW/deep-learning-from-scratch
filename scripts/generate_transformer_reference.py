#!/usr/bin/env python3
"""Generate PyTorch golden .bin files for the Phase 3 full-transformer test.

Builds a 2-layer Pre-LN decoder-only transformer in PyTorch, initializes all
parameters deterministically, runs one forward + backward + AdamW step on a
dummy batch, and saves:
  - the initial parameters (C++ layout: linear weights stored transposed),
  - the dummy batch (tokens, targets) and the reference loss,
  - the updated parameters after the AdamW step.

The C++ test loads the initial parameters, runs forward + backward + AdamW,
and checks that every updated parameter matches (max_abs_error < 1e-4).

All files are raw little-endian FP32 under tests/data/phase3/transformer/.
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "tests", "data", "phase3", "transformer")
SEED = 42

# Model / data config (must match TransformerConfig in the C++ test).
V, C, H, T, L, MLP = 65, 96, 6, 17, 2, 4
EPS = 1e-5
B = 2

# AdamW hyperparameters (must match the C++ test).
LR = 1e-2
BETA1 = 0.9
BETA2 = 0.999
ADAMW_EPS = 1e-8
WEIGHT_DECAY = 0.1


def save(tensor: torch.Tensor, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tensor.detach().contiguous().cpu().float().numpy().tofile(path)


class Transformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.d = C // H
        self.emb = nn.Embedding(V, C)
        self.pos = nn.Parameter(torch.zeros(T, C))
        self.ln1 = nn.ModuleList([nn.LayerNorm(C, eps=EPS) for _ in range(L)])
        self.Wq = nn.ModuleList([nn.Linear(C, C, bias=False) for _ in range(L)])
        self.Wk = nn.ModuleList([nn.Linear(C, C, bias=False) for _ in range(L)])
        self.Wv = nn.ModuleList([nn.Linear(C, C, bias=False) for _ in range(L)])
        self.Wo = nn.ModuleList([nn.Linear(C, C, bias=False) for _ in range(L)])
        self.ln2 = nn.ModuleList([nn.LayerNorm(C, eps=EPS) for _ in range(L)])
        self.W1 = nn.ModuleList([nn.Linear(C, C * MLP) for _ in range(L)])
        self.W2 = nn.ModuleList([nn.Linear(C * MLP, C) for _ in range(L)])
        self.lnf = nn.LayerNorm(C, eps=EPS)
        self.Whead = nn.Linear(C, V, bias=False)

    def attn(self, x: torch.Tensor, l: int) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.Wq[l](x).view(b, t, H, self.d).transpose(1, 2)
        k = self.Wk[l](x).view(b, t, H, self.d).transpose(1, 2)
        v = self.Wv[l](x).view(b, t, H, self.d).transpose(1, 2)
        scale = 1.0 / math.sqrt(self.d)
        scores = torch.matmul(q, k.transpose(2, 3)) * scale
        mask = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device))
        probs = scores.masked_fill(~mask, float("-inf")).softmax(-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).reshape(b, t, C)
        return self.Wo[l](ctx)

    def mlp(self, x: torch.Tensor, l: int) -> torch.Tensor:
        return self.W2[l](F.gelu(self.W1[l](x)))

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        x = self.emb(tok) + self.pos
        for l in range(L):
            h1 = x + self.attn(self.ln1[l](x), l)
            x = h1 + self.mlp(self.ln2[l](h1), l)
        return self.Whead(self.lnf(x))


def save_grads(model: Transformer, suffix: str) -> None:
    save(model.emb.weight.grad, f"{OUT_DIR}/emb_{suffix}.bin")
    save(model.pos.grad, f"{OUT_DIR}/pos_{suffix}.bin")
    for l in range(L):
        save(model.ln1[l].weight.grad, f"{OUT_DIR}/ln1_gamma_{l}_{suffix}.bin")
        save(model.ln1[l].bias.grad, f"{OUT_DIR}/ln1_beta_{l}_{suffix}.bin")
        save(model.Wq[l].weight.grad.t(), f"{OUT_DIR}/Wq_{l}_{suffix}.bin")
        save(model.Wk[l].weight.grad.t(), f"{OUT_DIR}/Wk_{l}_{suffix}.bin")
        save(model.Wv[l].weight.grad.t(), f"{OUT_DIR}/Wv_{l}_{suffix}.bin")
        save(model.Wo[l].weight.grad.t(), f"{OUT_DIR}/Wo_{l}_{suffix}.bin")
        save(model.ln2[l].weight.grad, f"{OUT_DIR}/ln2_gamma_{l}_{suffix}.bin")
        save(model.ln2[l].bias.grad, f"{OUT_DIR}/ln2_beta_{l}_{suffix}.bin")
        save(model.W1[l].weight.grad.t(), f"{OUT_DIR}/W1_{l}_{suffix}.bin")
        save(model.W1[l].bias.grad, f"{OUT_DIR}/b1_{l}_{suffix}.bin")
        save(model.W2[l].weight.grad.t(), f"{OUT_DIR}/W2_{l}_{suffix}.bin")
        save(model.W2[l].bias.grad, f"{OUT_DIR}/b2_{l}_{suffix}.bin")
    save(model.lnf.weight.grad, f"{OUT_DIR}/lnf_gamma_{suffix}.bin")
    save(model.lnf.bias.grad, f"{OUT_DIR}/lnf_beta_{suffix}.bin")
    save(model.Whead.weight.grad.t(), f"{OUT_DIR}/Whead_{suffix}.bin")


def save_params(model: Transformer, suffix: str) -> None:
    save(model.emb.weight, f"{OUT_DIR}/emb_{suffix}.bin")
    save(model.pos, f"{OUT_DIR}/pos_{suffix}.bin")
    for l in range(L):
        save(model.ln1[l].weight, f"{OUT_DIR}/ln1_gamma_{l}_{suffix}.bin")
        save(model.ln1[l].bias, f"{OUT_DIR}/ln1_beta_{l}_{suffix}.bin")
        save(model.Wq[l].weight.t(), f"{OUT_DIR}/Wq_{l}_{suffix}.bin")
        save(model.Wk[l].weight.t(), f"{OUT_DIR}/Wk_{l}_{suffix}.bin")
        save(model.Wv[l].weight.t(), f"{OUT_DIR}/Wv_{l}_{suffix}.bin")
        save(model.Wo[l].weight.t(), f"{OUT_DIR}/Wo_{l}_{suffix}.bin")
        save(model.ln2[l].weight, f"{OUT_DIR}/ln2_gamma_{l}_{suffix}.bin")
        save(model.ln2[l].bias, f"{OUT_DIR}/ln2_beta_{l}_{suffix}.bin")
        save(model.W1[l].weight.t(), f"{OUT_DIR}/W1_{l}_{suffix}.bin")
        save(model.W1[l].bias, f"{OUT_DIR}/b1_{l}_{suffix}.bin")
        save(model.W2[l].weight.t(), f"{OUT_DIR}/W2_{l}_{suffix}.bin")
        save(model.W2[l].bias, f"{OUT_DIR}/b2_{l}_{suffix}.bin")
    save(model.lnf.weight, f"{OUT_DIR}/lnf_gamma_{suffix}.bin")
    save(model.lnf.bias, f"{OUT_DIR}/lnf_beta_{suffix}.bin")
    save(model.Whead.weight.t(), f"{OUT_DIR}/Whead_{suffix}.bin")


def main() -> None:
    torch.manual_seed(SEED)
    model = Transformer()
    for p in model.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.5)

    tokens = torch.randint(0, V, (B, T))
    targets = torch.randint(0, V, (B, T))

    save_params(model, "init")
    save(tokens, f"{OUT_DIR}/tokens.bin")
    save(targets, f"{OUT_DIR}/targets.bin")

    x_ref = model.emb(tokens) + model.pos
    save(x_ref, f"{OUT_DIR}/x_ref.bin")
    logits = model(tokens)
    save(logits, f"{OUT_DIR}/logits_ref.bin")
    loss = F.cross_entropy(logits.view(-1, V), targets.view(-1), reduction="mean")
    loss.backward()
    save(loss.reshape(1), f"{OUT_DIR}/loss_ref.bin")
    save_grads(model, "grad")

    opt = torch.optim.AdamW(
        model.parameters(), lr=LR, betas=(BETA1, BETA2), eps=ADAMW_EPS, weight_decay=WEIGHT_DECAY
    )
    opt.step()
    save_params(model, "updated")

    n_files = sum(len(files) for _, _, files in os.walk(OUT_DIR))
    print(f"Wrote {n_files} golden .bin files to {OUT_DIR}")
    print(f"model: V={V} C={C} H={H} T={T} L={L} mlp={MLP} batch={B}")
    print(f"adamw: lr={LR} beta1={BETA1} beta2={BETA2} eps={ADAMW_EPS} wd={WEIGHT_DECAY}")
    print(f"reference loss = {loss.item():.6f}")


if __name__ == "__main__":
    main()
