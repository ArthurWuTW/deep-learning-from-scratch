#pragma once

#include <vector>

#include "tensor.cuh"

// A 6-layer Llama-style decoder-only transformer, ~30M parameters.
//
//   d_model = 384, n_heads = 6 (d_head = 64), d_ff = 1024, seq_len = 256,
//   vocab = 50257 (gpt2 BPE), RMSNorm + RoPE + SwiGLU.
//
// Block layout (pre-norm, residual around both sublayers):
//
//   x -> RMSNorm1 -> attention (QKV, RoPE, causal softmax) -> + x
//     -> RMSNorm2 -> SwiGLU FFN -> + x
//
// The embedding and LM head share one weight matrix (tied): logits = h @ wte^T.
//
// All matrices are row-major. Linear weights are stored (in_features, out_features)
// so a projection is gemm(x, W, y, N, out, in, false, false).

struct LlamaConfig {
    int n_layers = 6;
    int d_model = 384;
    int n_heads = 6;
    int d_ff = 1024;
    int seq_len = 256;
    int vocab_size = 50257;
    float rms_eps = 1e-5f;
    float rope_base = 10000.0f;

    int d_head() const { return d_model / n_heads; }
};

// Parameters of one transformer block.
struct LlamaLayer {
    Tensor gamma1;   // (d_model,)      pre-attention RMSNorm
    Tensor gamma2;   // (d_model,)      pre-FFN RMSNorm
    Tensor wq, wk, wv, wo;             // (d_model, d_model)
    Tensor wgate, wup;                 // (d_model, d_ff)
    Tensor wdown;                      // (d_ff, d_model)
};

// Gradients for one block (same shapes as LlamaLayer).
struct LlamaLayerGrad {
    Tensor d_gamma1, d_gamma2;
    Tensor d_wq, d_wk, d_wv, d_wo;
    Tensor d_wgate, d_wup, d_wdown;
};

// Everything the backward pass needs from the forward pass. Sizes use
// N = batch * seq_len for the token-major tensors and B*H planes for attention.
struct LlamaActivations {
    int batch = 0;
    int seq_len = 0;

    Tensor x;              // (batch, seq_len, d_model) block input
    std::vector<Tensor> h1;// (N, d_model)      post RMSNorm1
    std::vector<Tensor> q, k, v;   // (N, d_model) projections
    std::vector<Tensor> q_h, k_h;  // (batch, heads, seq_len, d_head) after RoPE
    std::vector<Tensor> probs;     // (batch*heads*seq_len, seq_len) causal softmax
    std::vector<Tensor> attn;      // (batch, heads, seq_len, d_head)
    std::vector<Tensor> attn_bt;   // (N, d_model) merged
    std::vector<Tensor> x2;        // (batch, seq_len, d_model) after attention residual
    std::vector<Tensor> h2;        // (N, d_model) post RMSNorm2
    std::vector<Tensor> gate, up;  // (N, d_ff)
    std::vector<Tensor> act;       // (N, d_ff) swiglu output
    Tensor final_h;         // (N, d_model) after the final RMSNorm
    Tensor logits;          // (N, vocab_size)
    Tensor ce_probs;        // (N, vocab_size) softmax from the cross-entropy op
};

class LlamaModel {
public:
    explicit LlamaModel(const LlamaConfig& config);

    const LlamaConfig& config() const { return m_config; }

    // Tied embedding / LM head, shape (vocab_size, d_model).
    Tensor& embedding() { return m_wte; }
    const Tensor& embedding() const { return m_wte; }
    Tensor& embedding_grad() { return m_d_wte; }

    std::vector<LlamaLayer>& layers() { return m_layers; }
    const std::vector<LlamaLayer>& layers() const { return m_layers; }
    std::vector<LlamaLayerGrad>& grads() { return m_grads; }

    Tensor& final_gamma() { return m_gamma_final; }
    Tensor& final_gamma_grad() { return m_d_gamma_final; }

    // Zero every gradient buffer.
    void zero_grads();

    // ---- forward ----
    // tokens: (batch, seq_len) integer IDs. targets: (batch, seq_len) next-token
    // IDs. Returns the mean cross-entropy loss in nats.
    float forward(const float* tokens, const float* targets, int batch, LlamaActivations& act);

    // ---- backward ----
    // Fills every gradient buffer for a preceding forward() with the same
    // batch/seq_len. d_loss is 1/(batch*seq_len) per position for a mean loss.
    void backward(const LlamaActivations& act, float scale);

    // ---- optimizer ----
    // One AdamW step over every parameter, with warmup + cosine decay.
    // Returns the learning rate used.
    float adamw_step_all(float lr_peak, int warmup_steps, int total_steps, long long step,
                         float weight_decay);

    // Gradient clipping at max_norm across every parameter gradient.
    // Returns the pre-clip global L2 norm.
    float clip_grad_norm(float max_norm);

    // Number of scalar parameters.
    long long num_parameters() const;

private:
    LlamaConfig m_config;
    Tensor m_wte;                 // (vocab, d_model), tied with the LM head
    Tensor m_d_wte;
    Tensor m_gamma_final;         // (d_model,)
    Tensor m_d_gamma_final;
    std::vector<LlamaLayer> m_layers;
    std::vector<LlamaLayerGrad> m_grads;

    // AdamW moments, one (m, v) pair per parameter tensor.
    std::vector<Tensor> m_m_moments;
    std::vector<Tensor> m_v_moments;
    std::vector<Tensor*> m_param_list;
    std::vector<Tensor*> m_grad_list;

    Tensor m_cos, m_sin;   // (seq_len, d_head/2) RoPE tables
    Tensor m_tokens;       // (batch*seq,) token IDs from the last forward()
    Tensor m_targets;      // (batch*seq,) next-token IDs from the last forward()

    void build_rope_tables();
    void rebuild_optimizer_state();
};