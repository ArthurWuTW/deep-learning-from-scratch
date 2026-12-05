# TinyStories Model Architecture (tiny-cuda-dl v2)

A **6-layer Llama-style decoder-only transformer**, ~29.9M parameters, implemented
from scratch in C++17/CUDA (FP32, no cuBLAS/cuDNN). Source of truth:
`include/llm_model.cuh`, `src/llm_model.cu`, `src/llm_kernels.cu`.

## Configuration

| Property | Value | Notes |
|---|---|---|
| Layers | 6 | identical blocks, pre-norm |
| d_model | 384 | residual stream width |
| Heads | 6 | d_head = 384 / 6 = 64 |
| d_ff | 1024 | SwiGLU FFN width |
| seq_len | 256 | trained window; RoPE tables extend for generation |
| Vocab | 50257 | gpt2 BPE, **tied** embedding / LM head |
| Norm | RMSNorm | eps = 1e-5, no bias anywhere |
| Position | RoPE | base 10000, rotate-half convention |
| Activation | SwiGLU | `silu(gate) * up` |
| Params | 29,920,512 | embedding = 19.3M (64.5%), 6 blocks = 10.6M |

## Parameter breakdown

| Component | Shape | Count |
|---|---|---|
| `wte` (embedding + LM head, tied) | (50257, 384) | 19,298,688 |
| `gamma_final` | (384,) | 384 |
| Per block: `gamma1`, `gamma2` | (384,) ×2 | 768 |
| Per block: `wq`, `wk`, `wv`, `wo` | (384, 384) ×4 | 589,824 |
| Per block: `wgate`, `wup` | (384, 1024) ×2 | 786,432 |
| Per block: `wdown` | (1024, 384) | 393,216 |
| **One block total** | | **1,770,240** |
| **6 blocks** | | **10,621,440** |

## Full model — forward pass (training)

```mermaid
flowchart TD
    tokens["Input token IDs (B, T) — BPE, uint16"]
    tokens --> emb["Embedding gather from tied wte (50257, 384)"]
    emb --> x["Residual stream x (B, T, 384)"]

    x --> blocks["6x Transformer block (pre-norm, see detail below)"]
    blocks --> fnorm["Final RMSNorm (gamma_final, eps 1e-5)"]
    fnorm --> head["LM head (tied): logits = final_h @ wte^T"]
    head --> logits["Logits (B*T, 50257)"]

    logits -->|training| ce["Fused softmax cross-entropy vs next-token targets"]
    ce --> loss["Mean loss in nats (backward mirrors the graph)"]

    logits -->|inference| gen["KV-cache decode loop (batch 1)"]
    gen --> samp["Sampler: temperature 0.8, top-k 40, top-p 0.95"]
    samp -->|next token| blocks
    samp -->|"stop at endoftext (50256) or max-tokens"| text["Decoded story text"]
```

## One transformer block (×6) — detail

Pre-norm layout: residuals wrap **both** sublayers; every matmul is
`gemm(x, W, y, N, out, in)` with weights stored `(in_features, out_features)`,
row-major. `N = batch * seq_len`.

```mermaid
flowchart TD
    xin["x — block input (B, T, 384)"]

    xin --> n1["RMSNorm1 (gamma1): x / sqrt(mean(x^2)+eps) * gamma1"]
    n1 --> q["Q = h1 @ Wq (384, 384)"]
    n1 --> k["K = h1 @ Wk (384, 384)"]
    n1 --> v["V = h1 @ Wv (384, 384)"]

    q --> sq["head_split Q,K,V -> (B, 6 heads, T, 64)"]
    k --> sq
    v --> sq
    sq --> rope["RoPE: rotate Q and K in place by absolute position (cos/sin tables, base 10000)"]

    rope --> scores["scores = Q @ K^T / sqrt(64) — batched GEMM over B*6 head planes"]
    scores --> csm["Causal softmax (each position sees only the past)"]
    sq -->|V| av["attn = probs @ V (batched GEMM)"]
    csm --> av

    av --> merge["head_merge -> (N, 384)"]
    merge --> wo["attn_proj = attn @ Wo (384, 384)"]
    xin --> r1(("+"))
    wo --> r1
    r1 --> x2["x2 = x + attn_proj (B, T, 384)"]

    x2 --> n2["RMSNorm2 (gamma2)"]
    n2 --> gate["gate = h2 @ Wgate (384, 1024)"]
    n2 --> up["up = h2 @ Wup (384, 1024)"]
    gate --> swi["SwiGLU: act = silu(gate) * up — (N, 1024)"]
    up --> swi
    swi --> wdown["ffn = act @ Wdown (1024, 384)"]
    x2 --> r2(("+"))
    wdown --> r2
    r2 --> xout["x_out = x2 + ffn -> next block"]
```

## Inference — KV-cache decode path (`run_tinystories`)

Batch-1 autoregressive decoding. Each new token costs one pass through the
weights instead of a full prompt re-prefill: rotated K/V of all previous
positions live in a per-layer cache `(1, 6, max_len, 64)`, so the query row
attends to *every* cached position with a plain (non-causal) softmax.

```mermaid
flowchart TD
    prompt["Prompt token IDs (host)"] --> feed["decode_step(token) at cache position pos"]
    feed --> stack["Embed + full 6-layer stack, single row (1, 384)"]
    stack --> append["kv_append: write rotated K/V into cache, pos += 1"]
    append --> attend["scores = q @ K_cache[0..pos]^T / sqrt(64), plain softmax over all cached positions"]
    attend --> logits["Logits (50257,) on device"]
    logits --> sample["sample_from_logits: temperature -> top-k 40 -> top-p 0.95 (greedy argmax if temperature <= 0)"]
    sample -->|"halt: endoftext token or max-tokens reached"| out["Generated IDs -> decode via vocab_decode.bin -> story text"]
    sample -->|continue| feed
```

## Training recipe (`train_tinystories`)

- Data: BPE-encoded TinyStories (`data/train.bin`, 20M tokens; `data/val.bin`, 1M tokens).
- Batch 16 × seq 256, AdamW (warmup 500 + cosine to 0), weight decay 0.01, grad-clip 1.0
  (global L2 norm computed entirely on device).
- Checkpoints: raw `.bin` (magic `TCKP`) = config header + row-major FP32 weights in a
  fixed order; `run_tinystories` reloads them for inference.