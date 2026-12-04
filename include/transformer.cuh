#pragma once

#include <vector>

#include "tensor.cuh"

// 2-layer (configurable) Pre-LN decoder-only transformer block stack:
//
//   x = Embedding(tokens) + PosEmb
//   for each layer l:
//     h1 = x + Attention(LayerNorm1(x))
//     x  = h1 + MLP(LayerNorm2(h1))
//   logits = x @ Whead   (after a final LayerNorm)
//   loss   = mean softmax cross-entropy(logits, targets)
//
// Attention is multi-head with a causal (lower-triangular) mask. MLP is
// Linear -> GELU -> Linear. All ops are the raw CUDA kernels.
//
// forward() caches every activation needed by backward(); backward() fills the
// grad_* tensors. The optimizer step (AdamW) is applied separately.

struct TransformerConfig {
    int vocab = 65;
    int channels = 96;
    int heads = 6;
    int seq_len = 17;
    int layers = 2;
    int mlp_ratio = 4;
    float eps = 1e-5f;
};

class Transformer {
public:
    explicit Transformer(const TransformerConfig& cfg);

    // tokens/targets: host arrays of (batch * seq) FP32 holding integer token IDs.
    // Returns the mean cross-entropy loss.
    float forward(const float* tokens, const float* targets, int batch);

    // Fills all grad_* tensors. Must be called after forward().
    void backward();

    int batch() const { return m_batch; }
    int seq() const { return m_cfg.seq_len; }
    int channels() const { return m_cfg.channels; }
    int vocab() const { return m_cfg.vocab; }
    int layers() const { return m_cfg.layers; }

    // Parameters.
    Tensor& emb() { return m_emb; }
    Tensor& pos() { return m_pos; }
    Tensor& lnf_gamma() { return m_lnf_gamma; }
    Tensor& lnf_beta() { return m_lnf_beta; }
    Tensor& Whead() { return m_Whead; }
    // Logits of the most recent forward() call, shape (batch, seq, vocab). Used by
    // autoregressive generation to sample the next token.
    Tensor& logits() { return m_logits; }
    Tensor& ln1_gamma(int l) { return m_ln1_gamma[l]; }
    Tensor& ln1_beta(int l) { return m_ln1_beta[l]; }
    Tensor& Wq(int l) { return m_Wq[l]; }
    Tensor& Wk(int l) { return m_Wk[l]; }
    Tensor& Wv(int l) { return m_Wv[l]; }
    Tensor& Wo(int l) { return m_Wo[l]; }
    Tensor& ln2_gamma(int l) { return m_ln2_gamma[l]; }
    Tensor& ln2_beta(int l) { return m_ln2_beta[l]; }
    Tensor& W1(int l) { return m_W1[l]; }
    Tensor& b1(int l) { return m_b1[l]; }
    Tensor& W2(int l) { return m_W2[l]; }
    Tensor& b2(int l) { return m_b2[l]; }

    // Gradients (same shapes as the parameters above).
    Tensor& grad_emb() { return m_grad_emb; }
    Tensor& grad_pos() { return m_grad_pos; }
    Tensor& grad_lnf_gamma() { return m_grad_lnf_gamma; }
    Tensor& grad_lnf_beta() { return m_grad_lnf_beta; }
    Tensor& grad_Whead() { return m_grad_Whead; }
    Tensor& grad_ln1_gamma(int l) { return m_grad_ln1_gamma[l]; }
    Tensor& grad_ln1_beta(int l) { return m_grad_ln1_beta[l]; }
    Tensor& grad_Wq(int l) { return m_grad_Wq[l]; }
    Tensor& grad_Wk(int l) { return m_grad_Wk[l]; }
    Tensor& grad_Wv(int l) { return m_grad_Wv[l]; }
    Tensor& grad_Wo(int l) { return m_grad_Wo[l]; }
    Tensor& grad_ln2_gamma(int l) { return m_grad_ln2_gamma[l]; }
    Tensor& grad_ln2_beta(int l) { return m_grad_ln2_beta[l]; }
    Tensor& grad_W1(int l) { return m_grad_W1[l]; }
    Tensor& grad_b1(int l) { return m_grad_b1[l]; }
    Tensor& grad_W2(int l) { return m_grad_W2[l]; }
    Tensor& grad_b2(int l) { return m_grad_b2[l]; }

private:
    TransformerConfig m_cfg;
    int m_batch = 0;
    int m_d_head = 0;
    int m_c4 = 0;

    // Parameters.
    Tensor m_emb, m_pos;
    std::vector<Tensor> m_ln1_gamma, m_ln1_beta, m_Wq, m_Wk, m_Wv, m_Wo, m_ln2_gamma, m_ln2_beta,
        m_W1, m_b1, m_W2, m_b2;
    Tensor m_lnf_gamma, m_lnf_beta, m_Whead;

    // Gradients.
    Tensor m_grad_emb, m_grad_pos;
    std::vector<Tensor> m_grad_ln1_gamma, m_grad_ln1_beta, m_grad_Wq, m_grad_Wk, m_grad_Wv,
        m_grad_Wo, m_grad_ln2_gamma, m_grad_ln2_beta, m_grad_W1, m_grad_b1, m_grad_W2, m_grad_b2;
    Tensor m_grad_lnf_gamma, m_grad_lnf_beta, m_grad_Whead;

    // Cached activations (allocated in forward()).
    Tensor m_tokens, m_targets, m_x;
    std::vector<Tensor> m_ln1_out, m_ln1_mean, m_ln1_rstd, m_qh, m_kh, m_vh, m_scores, m_probs,
        m_ctx, m_ctxm, m_attn_out, m_h1, m_ln2_out, m_ln2_mean, m_ln2_rstd, m_mlp1, m_gelu_out,
        m_mlp_out, m_h2;
    Tensor m_lnf_out, m_lnf_mean, m_lnf_rstd, m_logits, m_ce_probs;
    Tensor m_loss_buf;  // 1-element buffer holding the forward loss (allocated once).

    // Scratch buffers (allocated in forward(), reused across backward()).
    struct Scratch {
        Tensor q;
        Tensor d_logits, d_h, d_lnf_out;
        Tensor d_mlp1, d_gelu_out, d_ln2_out, ln2_grad, d_h1;
        Tensor d_ctxm, d_ctx, d_probs, d_vh, d_scores, d_qh, d_kh;
        Tensor dq, dk, dv, d_ln1_out, tmp, ln1_grad;
    };
    Scratch m_scratch;
};
