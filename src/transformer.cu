#include "transformer.cuh"

#include <cmath>
#include <stdexcept>

#include "adamw.cuh"
#include "causal_softmax.cuh"
#include "embedding.cuh"
#include "elementwise.cuh"
#include "gelu.cuh"
#include "head_split.cuh"
#include "kernels.cuh"
#include "layernorm.cuh"
#include "softmax_cross_entropy.cuh"

namespace {

Tensor sameShape(const Tensor& t) {
    std::vector<int64_t> shape(static_cast<std::size_t>(t.ndim()));
    for (int i = 0; i < t.ndim(); ++i) {
        shape[static_cast<std::size_t>(i)] = t.dim(i);
    }
    return Tensor(std::move(shape));
}

}  // namespace

Transformer::Transformer(const TransformerConfig& cfg) : m_cfg(cfg) {
    const int V = cfg.vocab, C = cfg.channels, T = cfg.seq_len, L = cfg.layers;
    if (C % cfg.heads != 0) {
        throw std::invalid_argument("Transformer: channels must be divisible by heads");
    }
    m_d_head = C / cfg.heads;
    m_c4 = C * cfg.mlp_ratio;

    m_emb = Tensor({V, C});
    m_pos = Tensor({T, C});
    m_lnf_gamma = Tensor({C});
    m_lnf_beta = Tensor({C});
    m_Whead = Tensor({C, V});

    m_ln1_gamma.resize(L);
    m_ln1_beta.resize(L);
    m_Wq.resize(L);
    m_Wk.resize(L);
    m_Wv.resize(L);
    m_Wo.resize(L);
    m_ln2_gamma.resize(L);
    m_ln2_beta.resize(L);
    m_W1.resize(L);
    m_b1.resize(L);
    m_W2.resize(L);
    m_b2.resize(L);
    for (int l = 0; l < L; ++l) {
        m_ln1_gamma[l] = Tensor({C});
        m_ln1_beta[l] = Tensor({C});
        m_Wq[l] = Tensor({C, C});
        m_Wk[l] = Tensor({C, C});
        m_Wv[l] = Tensor({C, C});
        m_Wo[l] = Tensor({C, C});
        m_ln2_gamma[l] = Tensor({C});
        m_ln2_beta[l] = Tensor({C});
        m_W1[l] = Tensor({C, m_c4});
        m_b1[l] = Tensor({m_c4});
        m_W2[l] = Tensor({m_c4, C});
        m_b2[l] = Tensor({C});
    }

    // Gradients mirror the parameter shapes.
    m_grad_emb = sameShape(m_emb);
    m_grad_pos = sameShape(m_pos);
    m_grad_lnf_gamma = sameShape(m_lnf_gamma);
    m_grad_lnf_beta = sameShape(m_lnf_beta);
    m_grad_Whead = sameShape(m_Whead);
    m_grad_ln1_gamma.resize(L);
    m_grad_ln1_beta.resize(L);
    m_grad_Wq.resize(L);
    m_grad_Wk.resize(L);
    m_grad_Wv.resize(L);
    m_grad_Wo.resize(L);
    m_grad_ln2_gamma.resize(L);
    m_grad_ln2_beta.resize(L);
    m_grad_W1.resize(L);
    m_grad_b1.resize(L);
    m_grad_W2.resize(L);
    m_grad_b2.resize(L);
    for (int l = 0; l < L; ++l) {
        m_grad_ln1_gamma[l] = sameShape(m_ln1_gamma[l]);
        m_grad_ln1_beta[l] = sameShape(m_ln1_beta[l]);
        m_grad_Wq[l] = sameShape(m_Wq[l]);
        m_grad_Wk[l] = sameShape(m_Wk[l]);
        m_grad_Wv[l] = sameShape(m_Wv[l]);
        m_grad_Wo[l] = sameShape(m_Wo[l]);
        m_grad_ln2_gamma[l] = sameShape(m_ln2_gamma[l]);
        m_grad_ln2_beta[l] = sameShape(m_ln2_beta[l]);
        m_grad_W1[l] = sameShape(m_W1[l]);
        m_grad_b1[l] = sameShape(m_b1[l]);
        m_grad_W2[l] = sameShape(m_W2[l]);
        m_grad_b2[l] = sameShape(m_b2[l]);
    }

    // Per-layer activation vectors (filled in forward()).
    m_ln1_out.resize(L);
    m_ln1_mean.resize(L);
    m_ln1_rstd.resize(L);
    m_qh.resize(L);
    m_kh.resize(L);
    m_vh.resize(L);
    m_scores.resize(L);
    m_probs.resize(L);
    m_ctx.resize(L);
    m_ctxm.resize(L);
    m_attn_out.resize(L);
    m_h1.resize(L);
    m_ln2_out.resize(L);
    m_ln2_mean.resize(L);
    m_ln2_rstd.resize(L);
    m_mlp1.resize(L);
    m_gelu_out.resize(L);
    m_mlp_out.resize(L);
    m_h2.resize(L);
}

float Transformer::forward(const float* tokens, const float* targets, int batch) {
    const int B = batch, T = m_cfg.seq_len, C = m_cfg.channels, V = m_cfg.vocab;
    const int H = m_cfg.heads, d = m_d_head, C4 = m_c4, L = m_cfg.layers;
    const int BT = B * T, BH = B * H;
    const float scale = 1.0f / std::sqrt(static_cast<double>(d));

    // Allocate the activation / scratch buffers once and reuse them across calls
    // (reallocating every step would mean a synchronous cudaFree per tensor). They
    // are only reallocated when the batch size changes.
    if (!m_x.data() || m_batch != B) {
        m_batch = B;

        m_tokens = Tensor({BT});
        m_targets = Tensor({BT});
        m_x = Tensor({B, T, C});
        m_logits = Tensor({B, T, V});
        m_ce_probs = Tensor({B, T, V});
        m_lnf_out = Tensor({B, T, C});
        m_lnf_mean = Tensor({BT});
        m_lnf_rstd = Tensor({BT});
        m_loss_buf = Tensor({1});
        m_scratch.q = Tensor({B, T, C});
        m_scratch.d_logits = Tensor({B, T, V});
        m_scratch.d_h = Tensor({B, T, C});
        m_scratch.d_lnf_out = Tensor({B, T, C});
        m_scratch.d_mlp1 = Tensor({B, T, C4});
        m_scratch.d_gelu_out = Tensor({B, T, C4});
        m_scratch.d_ln2_out = Tensor({B, T, C});
        m_scratch.ln2_grad = Tensor({B, T, C});
        m_scratch.d_h1 = Tensor({B, T, C});
        m_scratch.d_ctxm = Tensor({B, T, C});
        m_scratch.d_ctx = Tensor({BH, T, d});
        m_scratch.d_probs = Tensor({BH, T, T});
        m_scratch.d_vh = Tensor({BH, T, d});
        m_scratch.d_scores = Tensor({BH, T, T});
        m_scratch.d_qh = Tensor({BH, T, d});
        m_scratch.d_kh = Tensor({BH, T, d});
        m_scratch.dq = Tensor({B, T, C});
        m_scratch.dk = Tensor({B, T, C});
        m_scratch.dv = Tensor({B, T, C});
        m_scratch.d_ln1_out = Tensor({B, T, C});
        m_scratch.tmp = Tensor({B, T, C});
        m_scratch.ln1_grad = Tensor({B, T, C});

        for (int l = 0; l < L; ++l) {
            m_ln1_out[l] = Tensor({B, T, C});
            m_ln1_mean[l] = Tensor({BT});
            m_ln1_rstd[l] = Tensor({BT});
            m_qh[l] = Tensor({BH, T, d});
            m_kh[l] = Tensor({BH, T, d});
            m_vh[l] = Tensor({BH, T, d});
            m_scores[l] = Tensor({BH, T, T});
            m_probs[l] = Tensor({BH, T, T});
            m_ctx[l] = Tensor({BH, T, d});
            m_ctxm[l] = Tensor({B, T, C});
            m_attn_out[l] = Tensor({B, T, C});
            m_h1[l] = Tensor({B, T, C});
            m_ln2_out[l] = Tensor({B, T, C});
            m_ln2_mean[l] = Tensor({BT});
            m_ln2_rstd[l] = Tensor({BT});
            m_mlp1[l] = Tensor({B, T, C4});
            m_gelu_out[l] = Tensor({B, T, C4});
            m_mlp_out[l] = Tensor({B, T, C});
            m_h2[l] = Tensor({B, T, C});
        }
    }

    // Upload this call's inputs (buffers may be reused across calls).
    m_tokens.copyFromHost(tokens);
    m_targets.copyFromHost(targets);

    // Embedding + positional embedding.
    embedding_forward(m_emb.data(), m_pos.data(), m_tokens.data(), m_x.data(), B, T, V, C);

    const float* h_in = m_x.data();
    for (int l = 0; l < L; ++l) {
        // Pre-LN attention.
        layernorm_forward(h_in, m_ln1_gamma[l].data(), m_ln1_beta[l].data(), m_ln1_out[l].data(),
                          m_ln1_mean[l].data(), m_ln1_rstd[l].data(), BT, C, m_cfg.eps);
        gemm(m_ln1_out[l].data(), m_Wq[l].data(), m_scratch.q.data(), BT, C, C, false, false);
        head_split(m_scratch.q.data(), m_qh[l].data(), B, T, H, d);
        gemm(m_ln1_out[l].data(), m_Wk[l].data(), m_scratch.q.data(), BT, C, C, false, false);
        head_split(m_scratch.q.data(), m_kh[l].data(), B, T, H, d);
        gemm(m_ln1_out[l].data(), m_Wv[l].data(), m_scratch.q.data(), BT, C, C, false, false);
        head_split(m_scratch.q.data(), m_vh[l].data(), B, T, H, d);
        batched_gemm(m_qh[l].data(), m_kh[l].data(), m_scores[l].data(), BH, T, T, d,
                     static_cast<long long>(T) * d, static_cast<long long>(T) * d,
                     static_cast<long long>(T) * T, false, true);
        scale_inplace(m_scores[l].data(), scale, BH * T * T);
        causal_softmax_forward(m_scores[l].data(), m_probs[l].data(), BH * T, T);
        batched_gemm(m_probs[l].data(), m_vh[l].data(), m_ctx[l].data(), BH, T, d, T,
                     static_cast<long long>(T) * T, static_cast<long long>(T) * d,
                     static_cast<long long>(T) * d, false, false);
        head_merge(m_ctx[l].data(), m_ctxm[l].data(), B, T, H, d);
        gemm(m_ctxm[l].data(), m_Wo[l].data(), m_attn_out[l].data(), BT, C, C, false, false);
        // Residual 1.
        add_to(h_in, m_attn_out[l].data(), m_h1[l].data(), BT * C);
        // Pre-LN MLP.
        layernorm_forward(m_h1[l].data(), m_ln2_gamma[l].data(), m_ln2_beta[l].data(),
                          m_ln2_out[l].data(), m_ln2_mean[l].data(), m_ln2_rstd[l].data(), BT, C,
                          m_cfg.eps);
        gemm(m_ln2_out[l].data(), m_W1[l].data(), m_mlp1[l].data(), BT, C4, C, false, false);
        add_bias(m_mlp1[l].data(), m_b1[l].data(), BT, C4);
        gelu_forward(m_mlp1[l].data(), m_gelu_out[l].data(), BT * C4);
        gemm(m_gelu_out[l].data(), m_W2[l].data(), m_mlp_out[l].data(), BT, C, C4, false, false);
        add_bias(m_mlp_out[l].data(), m_b2[l].data(), BT, C);
        // Residual 2.
        add_to(m_h1[l].data(), m_mlp_out[l].data(), m_h2[l].data(), BT * C);
        h_in = m_h2[l].data();
    }

    // Final LayerNorm + logits + loss.
    layernorm_forward(h_in, m_lnf_gamma.data(), m_lnf_beta.data(), m_lnf_out.data(),
                      m_lnf_mean.data(), m_lnf_rstd.data(), BT, C, m_cfg.eps);
    gemm(m_lnf_out.data(), m_Whead.data(), m_logits.data(), BT, V, C, false, false);
    softmax_cross_entropy_forward(m_logits.data(), m_targets.data(), m_ce_probs.data(),
                                  m_loss_buf.data(), BT, V);
    const std::vector<float> loss_host = m_loss_buf.copyToHost();
    return loss_host[0];
}

void Transformer::backward() {
    const int B = m_batch, T = m_cfg.seq_len, C = m_cfg.channels, V = m_cfg.vocab;
    const int H = m_cfg.heads, d = m_d_head, C4 = m_c4, L = m_cfg.layers;
    const int BT = B * T, BH = B * H;
    const float scale = 1.0f / std::sqrt(static_cast<double>(d));
    Scratch& s = m_scratch;

    // Cross-entropy backward.
    softmax_cross_entropy_backward(m_ce_probs.data(), m_targets.data(), s.d_logits.data(), BT, V);

    // Final LayerNorm backward.
    gemm(m_lnf_out.data(), s.d_logits.data(), m_grad_Whead.data(), C, V, BT, true, false);
    gemm(s.d_logits.data(), m_Whead.data(), s.d_lnf_out.data(), BT, C, V, false, true);
    layernorm_backward(m_h2[L - 1].data(), s.d_lnf_out.data(), m_lnf_gamma.data(),
                       m_lnf_mean.data(), m_lnf_rstd.data(), s.d_h.data(), m_grad_lnf_gamma.data(),
                       m_grad_lnf_beta.data(), BT, C);

    for (int l = L - 1; l >= 0; --l) {
        // MLP backward (d_mlp_out = d_h, since h2 = h1 + mlp_out).
        gemm(s.d_h.data(), m_W2[l].data(), s.d_gelu_out.data(), BT, C4, C, false, true);
        gemm(m_gelu_out[l].data(), s.d_h.data(), m_grad_W2[l].data(), C4, C, BT, true, false);
        colsum(s.d_h.data(), m_grad_b2[l].data(), BT, C);
        gelu_backward(m_mlp1[l].data(), s.d_gelu_out.data(), s.d_mlp1.data(), BT * C4);
        gemm(m_ln2_out[l].data(), s.d_mlp1.data(), m_grad_W1[l].data(), C, C4, BT, true, false);
        colsum(s.d_mlp1.data(), m_grad_b1[l].data(), BT, C4);
        gemm(s.d_mlp1.data(), m_W1[l].data(), s.d_ln2_out.data(), BT, C, C4, false, true);
        // LayerNorm2 backward.
        layernorm_backward(m_h1[l].data(), s.d_ln2_out.data(), m_ln2_gamma[l].data(),
                          m_ln2_mean[l].data(), m_ln2_rstd[l].data(), s.ln2_grad.data(),
                          m_grad_ln2_gamma[l].data(), m_grad_ln2_beta[l].data(), BT, C);
        // d_h1 = d_h + d_ln2.
        add_to(s.d_h.data(), s.ln2_grad.data(), s.d_h1.data(), BT * C);
        // Attention backward (d_attn_out = d_h1).
        gemm(s.d_h1.data(), m_Wo[l].data(), s.d_ctxm.data(), BT, C, C, false, true);
        gemm(m_ctxm[l].data(), s.d_h1.data(), m_grad_Wo[l].data(), C, C, BT, true, false);
        head_split(s.d_ctxm.data(), s.d_ctx.data(), B, T, H, d);
        batched_gemm(s.d_ctx.data(), m_vh[l].data(), s.d_probs.data(), BH, T, T, d,
                     static_cast<long long>(T) * d, static_cast<long long>(T) * d,
                     static_cast<long long>(T) * T, false, true);
        batched_gemm(m_probs[l].data(), s.d_ctx.data(), s.d_vh.data(), BH, T, d, T,
                     static_cast<long long>(T) * T, static_cast<long long>(T) * d,
                     static_cast<long long>(T) * d, true, false);
        causal_softmax_backward(m_probs[l].data(), s.d_probs.data(), s.d_scores.data(), BH * T, T);
        scale_inplace(s.d_scores.data(), scale, BH * T * T);
        batched_gemm(s.d_scores.data(), m_kh[l].data(), s.d_qh.data(), BH, T, d, T,
                     static_cast<long long>(T) * T, static_cast<long long>(T) * d,
                     static_cast<long long>(T) * d, false, false);
        batched_gemm(s.d_scores.data(), m_qh[l].data(), s.d_kh.data(), BH, T, d, T,
                     static_cast<long long>(T) * T, static_cast<long long>(T) * d,
                     static_cast<long long>(T) * d, true, false);
        head_merge(s.d_qh.data(), s.dq.data(), B, T, H, d);
        head_merge(s.d_kh.data(), s.dk.data(), B, T, H, d);
        head_merge(s.d_vh.data(), s.dv.data(), B, T, H, d);
        gemm(m_ln1_out[l].data(), s.dq.data(), m_grad_Wq[l].data(), C, C, BT, true, false);
        gemm(m_ln1_out[l].data(), s.dk.data(), m_grad_Wk[l].data(), C, C, BT, true, false);
        gemm(m_ln1_out[l].data(), s.dv.data(), m_grad_Wv[l].data(), C, C, BT, true, false);
        gemm(s.dq.data(), m_Wq[l].data(), s.d_ln1_out.data(), BT, C, C, false, true);
        gemm(s.dk.data(), m_Wk[l].data(), s.tmp.data(), BT, C, C, false, true);
        add_inplace(s.d_ln1_out.data(), s.tmp.data(), BT * C);
        gemm(s.dv.data(), m_Wv[l].data(), s.tmp.data(), BT, C, C, false, true);
        add_inplace(s.d_ln1_out.data(), s.tmp.data(), BT * C);
        // LayerNorm1 backward.
        const float* h_in_ptr = (l == 0) ? m_x.data() : m_h2[l - 1].data();
        layernorm_backward(h_in_ptr, s.d_ln1_out.data(), m_ln1_gamma[l].data(),
                           m_ln1_mean[l].data(), m_ln1_rstd[l].data(), s.ln1_grad.data(),
                           m_grad_ln1_gamma[l].data(), m_grad_ln1_beta[l].data(), BT, C);
        // d_h (for the next, earlier layer) = d_h1 + d_ln1.
        add_to(s.d_h1.data(), s.ln1_grad.data(), s.d_h.data(), BT * C);
    }

    // Embedding backward (d_h is now the gradient w.r.t. the embedding output).
    embedding_backward(m_tokens.data(), s.d_h.data(), m_grad_emb.data(), m_grad_pos.data(), B, T,
                       V, C);
}
