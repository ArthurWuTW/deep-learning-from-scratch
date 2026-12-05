#include "llm_model.cuh"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "adamw.cuh"
#include "causal_softmax.cuh"
#include "cuda_utils.cuh"
#include "kernels.cuh"
#include "head_split.cuh"
#include "elementwise.cuh"
#include "llm_kernels.cuh"
#include "softmax_cross_entropy.cuh"

namespace {

// Token-id -> embedding-row gather. RoPE supplies position information, so the
// model has no learned positional table and the embedding is a pure gather.
__global__ void embed_gather_kernel(const float* __restrict__ wte,
                                    const float* __restrict__ tokens, float* __restrict__ out,
                                    int64_t n_tokens, int64_t d_model) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * d_model) {
        return;
    }
    const int64_t token = idx / d_model;
    const int64_t c = idx % d_model;
    out[idx] = wte[static_cast<int64_t>(tokens[token]) * d_model + c];
}

// Scatter-add of d_out rows back into the tied embedding gradient. Multiple
// positions can share a token ID, so this must accumulate.
__global__ void embed_scatter_kernel(const float* __restrict__ d_out,
                                     const float* __restrict__ tokens, float* __restrict__ d_wte,
                                     int64_t n_tokens, int64_t d_model) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * d_model) {
        return;
    }
    const int64_t token = idx / d_model;
    const int64_t c = idx % d_model;
    atomicAdd(d_wte + static_cast<int64_t>(tokens[token]) * d_model + c, d_out[idx]);
}

// In-place scaling, used for the 1/sqrt(d_head) attention scale. Grid-strided
// so the blocks_for() cap on the grid size cannot skip elements.
__global__ void scale_kernel(float* __restrict__ x, int64_t n, float factor) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n;
         idx += stride) {
        x[idx] *= factor;
    }
}

// out = a + b. Used for the two residual connections. Grid-strided like
// scale_kernel.
__global__ void add_kernel(float* __restrict__ out, const float* __restrict__ a,
                           const float* __restrict__ b, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n;
         idx += stride) {
        out[idx] = a[idx] + b[idx];
    }
}

// Appends one token's K and V rows to a (1, heads, max_len, d_head) cache
// plane at position `pos`. k_new / v_new are (1, heads, 1, d_head) contiguous;
// the cache plane is addressed as (heads, max_len, d_head).
__global__ void kv_append_kernel(const float* __restrict__ k_new, const float* __restrict__ v_new,
                                 float* __restrict__ k_cache, float* __restrict__ v_cache,
                                 int heads, int dh, int pos, int max_len) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(heads) * dh) {
        return;
    }
    const int64_t hh = idx / dh;
    const int64_t j = idx % dh;
    const int64_t dst = (hh * max_len + pos) * dh + j;
    k_cache[dst] = k_new[idx];
    v_cache[dst] = v_new[idx];
}

// Host-side next-token sampling: temperature scaling, optional top-k and
// top-p (nucleus) filtering, then a uniform draw. temperature <= 0 is greedy.
int sample_from_logits(const float* logits, int vocab, const SamplingConfig& cfg,
                       std::mt19937& rng) {
    if (cfg.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }
    float maxv = logits[0];
    for (int i = 1; i < vocab; ++i) maxv = std::max(maxv, logits[i]);
    std::vector<double> probs(static_cast<std::size_t>(vocab));
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        probs[static_cast<std::size_t>(i)] =
            std::exp((static_cast<double>(logits[i]) - maxv) / cfg.temperature);
        sum += probs[static_cast<std::size_t>(i)];
    }
    // top-k: keep only the k highest-probability tokens
    if (cfg.top_k > 0 && cfg.top_k < vocab) {
        std::nth_element(probs.begin(), probs.begin() + (vocab - cfg.top_k), probs.end());
        const double cutoff = probs[static_cast<std::size_t>(vocab - cfg.top_k)];
        sum = 0.0;
        for (int i = 0; i < vocab; ++i) {
            if (probs[static_cast<std::size_t>(i)] < cutoff) {
                probs[static_cast<std::size_t>(i)] = 0.0;
            }
            sum += probs[static_cast<std::size_t>(i)];
        }
    }
    // top-p: walk tokens in decreasing probability until the cumulative mass
    // reaches top_p, then drop everything beyond the nucleus
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f && sum > 0.0) {
        std::vector<int> order(static_cast<std::size_t>(vocab));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&probs](int a, int b) { return probs[static_cast<std::size_t>(a)] >
                                                        probs[static_cast<std::size_t>(b)]; });
        double cum = 0.0;
        int keep_upto = vocab - 1;
        for (int i = 0; i < vocab; ++i) {
            cum += probs[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] / sum;
            if (cum >= cfg.top_p) {
                keep_upto = i;
                break;
            }
        }
        for (int i = keep_upto + 1; i < vocab; ++i) {
            probs[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] = 0.0;
        }
        sum = 0.0;
        for (int i = 0; i < vocab; ++i) sum += probs[static_cast<std::size_t>(i)];
    }
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng) * sum;
    double c = 0.0;
    for (int i = 0; i < vocab; ++i) {
        c += probs[static_cast<std::size_t>(i)];
        if (r < c) return i;
    }
    return vocab - 1;
}

// Owns the device-side pointer/size arrays that the gradient-clipping kernels
// read. Built once per clip so a training step does not allocate per tensor.
struct GradBufferSet {
    std::vector<const float*> host_ptrs;
    std::vector<int64_t> host_sizes;
    const float** d_ptrs = nullptr;
    int64_t* d_sizes = nullptr;
    float* d_scratch = nullptr;

    ~GradBufferSet() {
        if (d_ptrs != nullptr) cudaFree(const_cast<float**>(d_ptrs));
        if (d_sizes != nullptr) cudaFree(d_sizes);
        if (d_scratch != nullptr) cudaFree(d_scratch);
    }

    GradBufferSet() = default;
    GradBufferSet(const GradBufferSet&) = delete;
    GradBufferSet& operator=(const GradBufferSet&) = delete;
};

void upload_grad_list(GradBufferSet& set, const std::vector<const float*>& ptrs,
                      const std::vector<int64_t>& sizes) {
    const int num = static_cast<int>(ptrs.size());
    set.host_ptrs = ptrs;
    set.host_sizes = sizes;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&set.d_ptrs), sizeof(float*) * num));
    CUDA_CHECK(cudaMemcpy(const_cast<const float**>(set.d_ptrs), ptrs.data(), sizeof(float*) * num,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&set.d_sizes), sizeof(int64_t) * num));
    CUDA_CHECK(cudaMemcpy(set.d_sizes, sizes.data(), sizeof(int64_t) * num,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&set.d_scratch),
                          sizeof(float) * kGradClipScratchFloats));
}

int blocks_for(int64_t total) {
    const int64_t needed = (total + 255) / 256;
    return static_cast<int>(needed < 1 ? 1 : (needed > 8192 ? 8192 : needed));
}

}  // namespace

LlamaModel::LlamaModel(const LlamaConfig& config) : m_config(config) {
    if (config.d_model % config.n_heads != 0) {
        throw std::invalid_argument("LlamaModel: d_model must be divisible by n_heads");
    }
    m_wte = Tensor({config.vocab_size, config.d_model});
    m_d_wte = Tensor({config.vocab_size, config.d_model});
    m_gamma_final = Tensor({config.d_model});
    m_d_gamma_final = Tensor({config.d_model});

    m_layers.resize(config.n_layers);
    m_grads.resize(config.n_layers);
    const int d = config.d_model, f = config.d_ff;
    for (int l = 0; l < config.n_layers; ++l) {
        LlamaLayer& L = m_layers[l];
        L.gamma1 = Tensor({d});
        L.gamma2 = Tensor({d});
        L.wq = Tensor({d, d});
        L.wk = Tensor({d, d});
        L.wv = Tensor({d, d});
        L.wo = Tensor({d, d});
        L.wgate = Tensor({d, f});
        L.wup = Tensor({d, f});
        L.wdown = Tensor({f, d});

        LlamaLayerGrad& G = m_grads[l];
        G.d_gamma1 = Tensor({d});
        G.d_gamma2 = Tensor({d});
        G.d_wq = Tensor({d, d});
        G.d_wk = Tensor({d, d});
        G.d_wv = Tensor({d, d});
        G.d_wo = Tensor({d, d});
        G.d_wgate = Tensor({d, f});
        G.d_wup = Tensor({d, f});
        G.d_wdown = Tensor({f, d});
    }

    build_rope_tables(m_config.seq_len);
    m_tok_buf = Tensor({1});
    rebuild_optimizer_state();
}

void LlamaModel::build_rope_tables(int len) {
    if (len <= 0) {
        throw std::invalid_argument("build_rope_tables: len must be positive");
    }
    const int half = m_config.d_head() / 2;
    const int64_t n = static_cast<int64_t>(len) * half;
    std::vector<float> cos_t(static_cast<std::size_t>(n));
    std::vector<float> sin_t(static_cast<std::size_t>(n));
    for (int t = 0; t < len; ++t) {
        for (int j = 0; j < half; ++j) {
            const float inv_freq = 1.0f /
                                 std::pow(m_config.rope_base,
                                          static_cast<float>(2 * j) / m_config.d_head());
            const float angle = static_cast<float>(t) * inv_freq;
            cos_t[static_cast<std::size_t>(t) * half + j] = std::cos(angle);
            sin_t[static_cast<std::size_t>(t) * half + j] = std::sin(angle);
        }
    }
    m_cos = Tensor({len, half});
    m_sin = Tensor({len, half});
    m_cos.copyFromHost(cos_t.data());
    m_sin.copyFromHost(sin_t.data());
    m_rope_len = len;
}

void LlamaModel::ensure_rope_tables(int max_len) {
    if (max_len > m_rope_len) {
        build_rope_tables(max_len);
    }
}

void LlamaModel::rebuild_optimizer_state() {
    m_param_list.clear();
    m_grad_list.clear();
    m_m_moments.clear();
    m_v_moments.clear();

    auto add = [this](Tensor& p, Tensor& g) {
        m_param_list.push_back(&p);
        m_grad_list.push_back(&g);
        Tensor m({p.numElements()});
        Tensor v({p.numElements()});
        m.zero();
        v.zero();
        m_m_moments.push_back(std::move(m));
        m_v_moments.push_back(std::move(v));
    };

    add(m_wte, m_d_wte);
    add(m_gamma_final, m_d_gamma_final);
    for (int l = 0; l < m_config.n_layers; ++l) {
        LlamaLayer& L = m_layers[l];
        LlamaLayerGrad& G = m_grads[l];
        add(L.gamma1, G.d_gamma1);
        add(L.gamma2, G.d_gamma2);
        add(L.wq, G.d_wq);
        add(L.wk, G.d_wk);
        add(L.wv, G.d_wv);
        add(L.wo, G.d_wo);
        add(L.wgate, G.d_wgate);
        add(L.wup, G.d_wup);
        add(L.wdown, G.d_wdown);
    }
}

void LlamaModel::zero_grads() {
    m_d_wte.zero();
    m_d_gamma_final.zero();
    for (int l = 0; l < m_config.n_layers; ++l) {
        LlamaLayerGrad& G = m_grads[l];
        G.d_gamma1.zero();
        G.d_gamma2.zero();
        G.d_wq.zero();
        G.d_wk.zero();
        G.d_wv.zero();
        G.d_wo.zero();
        G.d_wgate.zero();
        G.d_wup.zero();
        G.d_wdown.zero();
    }
}

long long LlamaModel::num_parameters() const {
    long long total = m_wte.numElements() + m_gamma_final.numElements();
    for (const LlamaLayer& L : m_layers) {
        total += L.gamma1.numElements() + L.gamma2.numElements();
        total += L.wq.numElements() + L.wk.numElements() + L.wv.numElements() +
                 L.wo.numElements();
        total += L.wgate.numElements() + L.wup.numElements() + L.wdown.numElements();
    }
    return total;
}

// ---------------------------------------------------------------- forward --

float LlamaModel::forward(const float* tokens, const float* targets, int batch,
                          LlamaActivations& act) {
    const int d = m_config.d_model, f = m_config.d_ff, h = m_config.n_heads;
    const int dh = m_config.d_head(), T = m_config.seq_len;
    const int N = batch * T;
    const float eps = m_config.rms_eps;

    act.batch = batch;
    act.seq_len = T;
    act.x = Tensor({batch, T, d});
    act.x.zero();

    // ---- token embedding ----
    m_tokens = Tensor({static_cast<int64_t>(N)});
    m_targets = Tensor({static_cast<int64_t>(N)});
    CUDA_CHECK(cudaMemcpy(m_tokens.data(), tokens, sizeof(float) * N, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(m_targets.data(), targets, sizeof(float) * N, cudaMemcpyDeviceToDevice));
    const int64_t n_elem = static_cast<int64_t>(N) * d;
    embed_gather_kernel<<<blocks_for(n_elem), 256>>>(m_wte.data(), tokens, act.x.data(),
                                                     static_cast<int64_t>(N), d);
    CUDA_CHECK_LAST_ERROR();

    // ---- transformer blocks ----
    for (int l = 0; l < m_config.n_layers; ++l) {
        const LlamaLayer& L = m_layers[l];

        // Cache this block's input: act.x is a running residual stream that is
        // overwritten by later layers, and the backward needs each layer's own.
        act.x_in.push_back(Tensor({batch, T, d}));
        CUDA_CHECK(cudaMemcpy(act.x_in.back().data(), act.x.data(), sizeof(float) * n_elem,
                              cudaMemcpyDeviceToDevice));

        // pre-attention RMSNorm
        act.h1.push_back(Tensor({N, d}));
        rmsnorm_forward(act.x.data(), L.gamma1.data(), act.h1.back().data(), N, d, eps);

        // QKV projections: (N, d) @ (d, d) -> (N, d)
        act.q.push_back(Tensor({N, d}));
        act.k.push_back(Tensor({N, d}));
        act.v.push_back(Tensor({N, d}));
        gemm(act.h1.back().data(), L.wq.data(), act.q.back().data(), N, d, d, false, false);
        gemm(act.h1.back().data(), L.wk.data(), act.k.back().data(), N, d, d, false, false);
        gemm(act.h1.back().data(), L.wv.data(), act.v.back().data(), N, d, d, false, false);

        // (N, d) -> (batch, heads, T, dh), then rotate Q and K
        act.q_h.push_back(Tensor({batch, h, T, dh}));
        act.k_h.push_back(Tensor({batch, h, T, dh}));
        head_split(act.q.back().data(), act.q_h.back().data(), batch, T, h, dh);
        head_split(act.k.back().data(), act.k_h.back().data(), batch, T, h, dh);
        // V must be split too: the attention GEMMs index (batch, heads, T, d_head)
        // planes, while the projection output is (batch, T, heads, d_head).
        act.v_h.push_back(Tensor({batch, h, T, dh}));
        head_split(act.v.back().data(), act.v_h.back().data(), batch, T, h, dh);
        rope_forward(act.q_h.back().data(), act.k_h.back().data(), m_cos.data(), m_sin.data(),
                     batch, h, T, dh);

        // causal attention per (batch, head)
        const long long s_q = static_cast<long long>(T) * dh;
        const long long s_p = static_cast<long long>(T) * T;
        act.probs.push_back(Tensor({static_cast<int64_t>(batch) * h * T, T}));
        Tensor scores({static_cast<int64_t>(batch) * h * T, T});
        batched_gemm(act.q_h.back().data(), act.k_h.back().data(), scores.data(), batch * h, T, T,
                     dh, s_q, s_q, s_p, false, true);
        CUDA_CHECK_LAST_ERROR();
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        scale_kernel<<<blocks_for(scores.numElements()), 256>>>(scores.data(),
                                                               scores.numElements(), scale);
        CUDA_CHECK_LAST_ERROR();
        causal_softmax_forward(scores.data(), act.probs.back().data(), batch * h * T, T);

        act.attn.push_back(Tensor({batch, h, T, dh}));
        batched_gemm(act.probs.back().data(), act.v_h.back().data(), act.attn.back().data(),
                     batch * h, T, dh, T, s_p, s_q, s_q, false, false);
        CUDA_CHECK_LAST_ERROR();

        act.attn_bt.push_back(Tensor({N, d}));
        head_merge(act.attn.back().data(), act.attn_bt.back().data(), batch, T, h, dh);

        Tensor attn_proj({N, d});
        gemm(act.attn_bt.back().data(), L.wo.data(), attn_proj.data(), N, d, d, false, false);

        // residual
        act.x2.push_back(Tensor({batch, T, d}));
        add_kernel<<<blocks_for(n_elem), 256>>>(act.x2.back().data(), act.x.data(),
                                                attn_proj.data(), n_elem);
        CUDA_CHECK_LAST_ERROR();

        // pre-FFN RMSNorm
        act.h2.push_back(Tensor({N, d}));
        rmsnorm_forward(act.x2.back().data(), L.gamma2.data(), act.h2.back().data(), N, d, eps);

        act.gate.push_back(Tensor({N, f}));
        act.up.push_back(Tensor({N, f}));
        gemm(act.h2.back().data(), L.wgate.data(), act.gate.back().data(), N, f, d, false, false);
        gemm(act.h2.back().data(), L.wup.data(), act.up.back().data(), N, f, d, false, false);

        act.act.push_back(Tensor({N, f}));
        swiglu_forward(act.gate.back().data(), act.up.back().data(), act.act.back().data(),
                       static_cast<int64_t>(N) * f);

        Tensor ffn_proj({N, d});
        gemm(act.act.back().data(), L.wdown.data(), ffn_proj.data(), N, d, f, false, false);

        // residual
        add_kernel<<<blocks_for(n_elem), 256>>>(act.x.data(), act.x2.back().data(),
                                                ffn_proj.data(), n_elem);
        CUDA_CHECK_LAST_ERROR();
    }

    // ---- final RMSNorm + tied LM head ----
    act.final_h = Tensor({N, d});
    rmsnorm_forward(act.x.data(), m_gamma_final.data(), act.final_h.data(), N, d, eps);

    Tensor logits({N, m_config.vocab_size});
    gemm(act.final_h.data(), m_wte.data(), logits.data(), N, m_config.vocab_size, d, false, true);

    // p holds the full softmax (needed by the backward pass); loss is already
    // the mean over the N positions.
    act.ce_probs = Tensor({static_cast<int64_t>(N), m_config.vocab_size});
    float* d_loss = nullptr;
    CUDA_CHECK(cudaMalloc(&d_loss, sizeof(float)));
    softmax_cross_entropy_forward(logits.data(), targets, act.ce_probs.data(), d_loss, N,
                                  m_config.vocab_size);
    CUDA_CHECK_LAST_ERROR();
    // move into the activation cache only after logits has been consumed
    act.logits = std::move(logits);
    CUDA_CHECK_LAST_ERROR();
    float loss = 0.0f;
    CUDA_CHECK(cudaMemcpy(&loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_loss));
    return loss;
}
// ---------------------------------------------------------------- backward --
//
// Mirrors forward() in reverse. `scale` is 1/(batch*seq_len) for a mean loss;
// it is folded into the cross-entropy gradient so every downstream term is
// already scaled.

void LlamaModel::backward(const LlamaActivations& act, float scale) {
    const int d = m_config.d_model, f = m_config.d_ff, h = m_config.n_heads;
    const int dh = m_config.d_head(), T = act.seq_len;
    const int batch = act.batch;
    const int N = batch * T;
    const float eps = m_config.rms_eps;

    // ---- tied LM head ----
    // logits = final_h @ wte^T, so d_wte += d_logits^T @ final_h and
    // d_final_h = d_logits @ wte.
    Tensor d_logits({static_cast<int64_t>(N), m_config.vocab_size});
    // the backward needs the labels to subtract the one-hot target
    softmax_cross_entropy_backward(act.ce_probs.data(), m_targets.data(), d_logits.data(), N,
                                   m_config.vocab_size);
    // NOTE: softmax_cross_entropy_backward already folds in 1/batch, so the
    // mean-loss scale is applied here. Do not scale d_logits again.
    (void)scale;

    Tensor d_final_h({static_cast<int64_t>(N), d});
    gemm(d_logits.data(), m_wte.data(), d_final_h.data(), N, d, m_config.vocab_size, false, false);
    CUDA_CHECK_LAST_ERROR();

    // d_wte (vocab, d) = d_logits^T (vocab, N) @ final_h (N, d)
    Tensor d_wte_local({static_cast<int64_t>(m_config.vocab_size), d});
    gemm(d_logits.data(), act.final_h.data(), d_wte_local.data(), m_config.vocab_size, d, N, true,
         false);
    CUDA_CHECK_LAST_ERROR();
    // accumulate into the tied embedding gradient (the head and the embedding
    // share one matrix, so both contributions land here)
    add_inplace(m_d_wte.data(), d_wte_local.data(),
                static_cast<int>(d_wte_local.numElements()));
    CUDA_CHECK_LAST_ERROR();

    // ---- final RMSNorm backward ----
    // rmsnorm_backward recomputes rstd from its x argument, so x must be the
    // PRE-norm input: after forward() act.x holds the final residual stream,
    // which is exactly what fed the final RMSNorm (act.final_h is post-norm).
    Tensor d_x({static_cast<int64_t>(N), d});
    Tensor d_gamma_final_local({d});
    rmsnorm_backward(act.x.data(), m_gamma_final.data(), d_final_h.data(),
                     d_gamma_final_local.data(), N, d, eps);
    CUDA_CHECK_LAST_ERROR();
    add_inplace(m_d_gamma_final.data(), d_gamma_final_local.data(), d);
    CUDA_CHECK_LAST_ERROR();
    // rmsnorm_backward wrote d_x into d_final_h in place
    d_x = std::move(d_final_h);

    // ---- blocks, last to first ----
    for (int l = m_config.n_layers - 1; l >= 0; --l) {
        LlamaLayer& L = m_layers[l];
        LlamaLayerGrad& G = m_grads[l];
        const int i = l;

        // x2 = x + ffn_proj  ->  both branches see d_x
        Tensor d_x2({static_cast<int64_t>(N), d});
        CUDA_CHECK(cudaMemcpy(d_x2.data(), d_x.data(), sizeof(float) * d_x.numElements(),
                              cudaMemcpyDeviceToDevice));
        Tensor d_ffn_proj({static_cast<int64_t>(N), d});
        CUDA_CHECK(cudaMemcpy(d_ffn_proj.data(), d_x.data(), sizeof(float) * d_x.numElements(),
                              cudaMemcpyDeviceToDevice));

        // ---- FFN backward ----
        // ffn_proj = act @ wdown
        Tensor d_act({static_cast<int64_t>(N), f});
        gemm(d_ffn_proj.data(), L.wdown.data(), d_act.data(), N, f, d, false, true);
        CUDA_CHECK_LAST_ERROR();
        Tensor d_wdown({static_cast<int64_t>(f), d});
        gemm(act.act[i].data(), d_ffn_proj.data(), d_wdown.data(), f, d, N, true, false);
        CUDA_CHECK_LAST_ERROR();
        add_inplace(G.d_wdown.data(), d_wdown.data(), static_cast<int>(d_wdown.numElements()));
        CUDA_CHECK_LAST_ERROR();

        // act = swiglu(gate, up)
        Tensor d_gate({static_cast<int64_t>(N), f});
        Tensor d_up({static_cast<int64_t>(N), f});
        swiglu_backward(act.gate[i].data(), act.up[i].data(), d_act.data(), d_gate.data(),
                        d_up.data(), static_cast<int64_t>(N) * f);
        CUDA_CHECK_LAST_ERROR();

        // gate = h2 @ wgate ; up = h2 @ wup. Both branches feed h2, so d_h2 is
        // the sum of the two contributions.
        Tensor d_h2({static_cast<int64_t>(N), d});
        gemm(d_gate.data(), L.wgate.data(), d_h2.data(), N, d, f, false, true);
        CUDA_CHECK_LAST_ERROR();
        Tensor d_up_tmp({static_cast<int64_t>(N), d});
        gemm(d_up.data(), L.wup.data(), d_up_tmp.data(), N, d, f, false, true);
        CUDA_CHECK_LAST_ERROR();
        add_inplace(d_h2.data(), d_up_tmp.data(), static_cast<int>(d_h2.numElements()));
        CUDA_CHECK_LAST_ERROR();
        Tensor d_wgate({static_cast<int64_t>(d), f}), d_wup({static_cast<int64_t>(d), f});
        gemm(act.h2[i].data(), d_gate.data(), d_wgate.data(), d, f, N, true, false);
        gemm(act.h2[i].data(), d_up.data(), d_wup.data(), d, f, N, true, false);
        CUDA_CHECK_LAST_ERROR();
        add_inplace(G.d_wgate.data(), d_wgate.data(), static_cast<int>(d_wgate.numElements()));
        add_inplace(G.d_wup.data(), d_wup.data(), static_cast<int>(d_wup.numElements()));
        CUDA_CHECK_LAST_ERROR();

        // h2 = rmsnorm(x2, gamma2). rmsnorm_backward overwrites d_h2 in place
        // with the gradient w.r.t. h2's input, i.e. w.r.t. x2. Its x argument
        // must be the PRE-norm input act.x2[i], not the post-norm act.h2[i].
        Tensor d_gamma2({d});
        rmsnorm_backward(act.x2[i].data(), L.gamma2.data(), d_h2.data(), d_gamma2.data(), N, d,
                         eps);
        CUDA_CHECK_LAST_ERROR();
        // d_x2 receives contributions from both the FFN and the attention residual
        add_inplace(d_x2.data(), d_h2.data(), static_cast<int>(d_x2.numElements()));
        CUDA_CHECK_LAST_ERROR();
        add_inplace(G.d_gamma2.data(), d_gamma2.data(), d);
        CUDA_CHECK_LAST_ERROR();

        // ---- attention backward ----
        // attn_proj = attn_bt @ wo
        Tensor d_attn_bt({static_cast<int64_t>(N), d});
        gemm(d_x2.data(), L.wo.data(), d_attn_bt.data(), N, d, d, false, true);
        CUDA_CHECK_LAST_ERROR();
        Tensor d_wo({static_cast<int64_t>(d), d});
        gemm(act.attn_bt[i].data(), d_x2.data(), d_wo.data(), d, d, N, true, false);
        CUDA_CHECK_LAST_ERROR();
        add_inplace(G.d_wo.data(), d_wo.data(), static_cast<int>(d_wo.numElements()));
        CUDA_CHECK_LAST_ERROR();

        // merge heads back to (N, d)
        Tensor d_q({static_cast<int64_t>(N), d});
        Tensor d_k({static_cast<int64_t>(N), d});
        Tensor d_v({static_cast<int64_t>(N), d});
        // head_split is the exact inverse permutation of head_merge, so it also
        // carries a (N, d) token-major gradient back to (batch, heads, T, dh).
        Tensor d_attn({batch, h, T, dh});
        head_split(d_attn_bt.data(), d_attn.data(), batch, T, h, dh);

        const long long s_q = static_cast<long long>(T) * dh;
        const long long s_p = static_cast<long long>(T) * T;
        Tensor d_probs({static_cast<int64_t>(batch) * h * T, T});
        batched_gemm(d_attn.data(), act.v_h[i].data(), d_probs.data(), batch * h, T, T, dh, s_q,
                     s_q, s_p, false, true);
        CUDA_CHECK_LAST_ERROR();
        Tensor d_v_h({batch, h, T, dh});
        batched_gemm(act.probs[i].data(), d_attn.data(), d_v_h.data(), batch * h, T, dh, T, s_p,
                     s_q, s_q, true, false);
        CUDA_CHECK_LAST_ERROR();

        Tensor d_scores({static_cast<int64_t>(batch) * h * T, T});
        causal_softmax_backward(act.probs[i].data(), d_probs.data(), d_scores.data(), batch * h * T,
                                T);
        CUDA_CHECK_LAST_ERROR();
        // Undo the 1/sqrt(dh) folded into the forward scores: scores = z * s
        // with s = 1/sqrt(dh), so dL/dz = dL/d_scores * s. Multiply by s, not
        // 1/s (the old Transformer::backward does the same).
        scale_kernel<<<blocks_for(d_scores.numElements()), 256>>>(
            d_scores.data(), d_scores.numElements(), 1.0f / std::sqrt(static_cast<float>(dh)));
        CUDA_CHECK_LAST_ERROR();

        Tensor d_q_h({batch, h, T, dh}), d_k_h({batch, h, T, dh});
        batched_gemm(d_scores.data(), act.k_h[i].data(), d_q_h.data(), batch * h, T, dh, T, s_p,
                     s_q, s_q, false, false);
        batched_gemm(d_scores.data(), act.q_h[i].data(), d_k_h.data(), batch * h, T, dh, T, s_p,
                     s_q, s_q, true, false);
        CUDA_CHECK_LAST_ERROR();

        rope_backward(d_q_h.data(), d_k_h.data(), m_cos.data(), m_sin.data(), batch, h, T, dh);

        head_merge(d_q_h.data(), d_q.data(), batch, T, h, dh);
        head_merge(d_k_h.data(), d_k.data(), batch, T, h, dh);
        head_merge(d_v_h.data(), d_v.data(), batch, T, h, dh);

        // q/k/v = h1 @ w{q,k,v}; accumulate d_h1 over the three projections
        Tensor d_h1({static_cast<int64_t>(N), d});
        gemm(d_q.data(), L.wq.data(), d_h1.data(), N, d, d, false, true);
        CUDA_CHECK_LAST_ERROR();
        Tensor d_qkv_tmp({static_cast<int64_t>(N), d});
        gemm(d_k.data(), L.wk.data(), d_qkv_tmp.data(), N, d, d, false, true);
        CUDA_CHECK_LAST_ERROR();
        add_kernel<<<blocks_for(d_h1.numElements()), 256>>>(d_h1.data(), d_h1.data(),
                                                           d_qkv_tmp.data(),
                                                           d_h1.numElements());
        gemm(d_v.data(), L.wv.data(), d_qkv_tmp.data(), N, d, d, false, true);
        CUDA_CHECK_LAST_ERROR();
        add_kernel<<<blocks_for(d_h1.numElements()), 256>>>(d_h1.data(), d_h1.data(),
                                                           d_qkv_tmp.data(),
                                                           d_h1.numElements());
        CUDA_CHECK_LAST_ERROR();

        gemm(act.h1[i].data(), d_q.data(), G.d_wq.data(), d, d, N, true, false);
        gemm(act.h1[i].data(), d_k.data(), G.d_wk.data(), d, d, N, true, false);
        gemm(act.h1[i].data(), d_v.data(), G.d_wv.data(), d, d, N, true, false);
        CUDA_CHECK_LAST_ERROR();

        // h1 = rmsnorm(x, gamma1); rmsnorm_backward writes d_x in place over d_h1
        Tensor d_gamma1({d});
        rmsnorm_backward(act.x_in[i].data(), L.gamma1.data(), d_h1.data(), d_gamma1.data(), N, d,
                         eps);
        CUDA_CHECK_LAST_ERROR();
        add_inplace(G.d_gamma1.data(), d_gamma1.data(), d);
        CUDA_CHECK_LAST_ERROR();

        // d_x is the gradient w.r.t. this block's input. x2 = x + attn_proj, so
        // the residual passes d_x2 straight through in addition to the attention
        // path computed above.
        add_inplace(d_x2.data(), d_h1.data(), static_cast<int>(d_x2.numElements()));
        CUDA_CHECK_LAST_ERROR();
        d_x = std::move(d_x2);
    }

    // ---- embedding backward ----
    // d_x is the gradient w.r.t. the gathered embedding rows; scatter-add it
    // back into the tied embedding gradient.
    const int64_t n_tok = static_cast<int64_t>(act.batch) * act.seq_len;
    embed_scatter_kernel<<<blocks_for(n_tok * d), 256>>>(d_x.data(), m_tokens.data(),
                                                         m_d_wte.data(), n_tok, d);
    CUDA_CHECK_LAST_ERROR();
}

// ------------------------------------------------------------- optimizer ----

float LlamaModel::adamw_step_all(float lr_peak, int warmup_steps, int total_steps, long long step,
                                 float weight_decay) {
    // Linear warmup then cosine decay to zero, matching the usual LLM schedule.
    float lr = lr_peak;
    if (warmup_steps > 0 && step < warmup_steps) {
        lr = lr_peak * static_cast<float>(step + 1) / static_cast<float>(warmup_steps);
    } else if (total_steps > warmup_steps) {
        const float progress =
            static_cast<float>(step - warmup_steps) / static_cast<float>(total_steps - warmup_steps);
        const float clamped = progress < 0.0f ? 0.0f : (progress > 1.0f ? 1.0f : progress);
        lr = lr_peak * 0.5f * (1.0f + std::cos(3.14159265358979323846f * clamped));
    }

    for (std::size_t i = 0; i < m_param_list.size(); ++i) {
        Tensor& p = *m_param_list[i];
        // `step` is 0-based for the LR schedule, but AdamW's bias correction
        // counts updates from 1 (torch convention): bc = 1 - beta^t with
        // t = step + 1. Passing 0 would divide by bc1 = 0 and produce NaN.
        adamw_step(p.data(), m_grad_list[i]->data(), m_m_moments[i].data(), m_v_moments[i].data(),
                   static_cast<int>(p.numElements()), lr, 0.9f, 0.95f, 1e-8f, weight_decay,
                   step + 1);
    }
    CUDA_CHECK_LAST_ERROR();
    return lr;
}

float LlamaModel::clip_grad_norm(float max_norm) {
    // Build the device-side list of every parameter gradient once per call.
    std::vector<const float*> ptrs;
    std::vector<int64_t> sizes;
    ptrs.reserve(m_grad_list.size());
    sizes.reserve(m_grad_list.size());
    for (const Tensor* g : m_grad_list) {
        ptrs.push_back(g->data());
        sizes.push_back(g->numElements());
    }

    GradBufferSet set;
    upload_grad_list(set, ptrs, sizes);

    GradTensorList list;
    list.pointers = set.d_ptrs;
    list.sizes = set.d_sizes;
    list.num_tensors = static_cast<int>(ptrs.size());

    Tensor out_norm({1});
    global_grad_norm_and_clip(list, max_norm, set.d_scratch, out_norm.data());
    CUDA_CHECK(cudaDeviceSynchronize());

    float norm = 0.0f;
    CUDA_CHECK(cudaMemcpy(&norm, out_norm.data(), sizeof(float), cudaMemcpyDeviceToHost));
    return norm;
}

// ------------------------------------------------------- KV-cache inference --
//
// decode_step() replays the forward stack for a single token at batch size 1.
// No activations are stored: each layer reads the K/V of all previous
// positions from the cache, so a generated token costs one pass through the
// weights instead of a full re-prefill of the prompt.

void LlamaModel::init_kv_cache(KVCache& cache, int max_len) {
    if (max_len <= 0) {
        throw std::invalid_argument("init_kv_cache: max_len must be positive");
    }
    cache.max_len = max_len;
    cache.pos = 0;
    cache.k.resize(static_cast<std::size_t>(m_config.n_layers));
    cache.v.resize(static_cast<std::size_t>(m_config.n_layers));
    for (int l = 0; l < m_config.n_layers; ++l) {
        cache.k[static_cast<std::size_t>(l)] = Tensor({1, m_config.n_heads, max_len, m_config.d_head()});
        cache.v[static_cast<std::size_t>(l)] = Tensor({1, m_config.n_heads, max_len, m_config.d_head()});
    }
}

void LlamaModel::reset_kv_cache(KVCache& cache) {
    cache.pos = 0;
}

void LlamaModel::decode_step(int token, KVCache& cache, float* logits_out) {
    const int d = m_config.d_model, f = m_config.d_ff, h = m_config.n_heads;
    const int dh = m_config.d_head();
    const int half = dh / 2;
    const float eps = m_config.rms_eps;
    const int pos = cache.pos;
    if (pos >= cache.max_len) {
        throw std::out_of_range("decode_step: KV cache is full");
    }
    if (pos >= m_rope_len) {
        throw std::out_of_range("decode_step: RoPE tables do not cover this position");
    }

    // token ID -> device scratch (embed_gather reads IDs from device memory)
    const float tok_f = static_cast<float>(token);
    CUDA_CHECK(cudaMemcpy(m_tok_buf.data(), &tok_f, sizeof(float), cudaMemcpyHostToDevice));

    Tensor x({1, d});
    embed_gather_kernel<<<blocks_for(d), 256>>>(m_wte.data(), m_tok_buf.data(), x.data(), 1, d);
    CUDA_CHECK_LAST_ERROR();

    for (int l = 0; l < m_config.n_layers; ++l) {
        const LlamaLayer& L = m_layers[l];

        Tensor h1({1, d});
        rmsnorm_forward(x.data(), L.gamma1.data(), h1.data(), 1, d, eps);

        Tensor q({1, d}), k({1, d}), v({1, d});
        gemm(h1.data(), L.wq.data(), q.data(), 1, d, d, false, false);
        gemm(h1.data(), L.wk.data(), k.data(), 1, d, d, false, false);
        gemm(h1.data(), L.wv.data(), v.data(), 1, d, d, false, false);

        Tensor q_h({1, h, 1, dh}), k_h({1, h, 1, dh}), v_h({1, h, 1, dh});
        head_split(q.data(), q_h.data(), 1, 1, h, dh);
        head_split(k.data(), k_h.data(), 1, 1, h, dh);
        head_split(v.data(), v_h.data(), 1, 1, h, dh);
        // Rotate at the absolute position: the tables are offset by pos rows.
        rope_forward(q_h.data(), k_h.data(), m_cos.data() + static_cast<int64_t>(pos) * half,
                     m_sin.data() + static_cast<int64_t>(pos) * half, 1, h, 1, dh);

        kv_append_kernel<<<blocks_for(h * dh), 256>>>(k_h.data(), v_h.data(), cache.k[l].data(),
                                                      cache.v[l].data(), h, dh, pos, cache.max_len);
        CUDA_CHECK_LAST_ERROR();

        // scores = q @ K_cache[0..pos]^T / sqrt(dh), one row per head
        const int kv_len = pos + 1;
        Tensor scores({1, h, 1, kv_len});
        batched_gemm(q_h.data(), cache.k[l].data(), scores.data(), h, 1, kv_len, dh, dh,
                     static_cast<long long>(cache.max_len) * dh, kv_len, false, true);
        CUDA_CHECK_LAST_ERROR();
        scale_kernel<<<blocks_for(scores.numElements()), 256>>>(
            scores.data(), scores.numElements(), 1.0f / std::sqrt(static_cast<float>(dh)));
        CUDA_CHECK_LAST_ERROR();
        // Every cached position is visible (they are all in the past), so a
        // plain softmax replaces the causal one used by forward().
        Tensor probs({1, h, 1, kv_len});
        softmax_forward(scores.data(), probs.data(), h, kv_len);
        Tensor attn({1, h, 1, dh});
        batched_gemm(probs.data(), cache.v[l].data(), attn.data(), h, 1, dh, kv_len, kv_len,
                     static_cast<long long>(cache.max_len) * dh, dh, false, false);
        CUDA_CHECK_LAST_ERROR();

        Tensor attn_bt({1, d});
        head_merge(attn.data(), attn_bt.data(), 1, 1, h, dh);
        Tensor attn_proj({1, d});
        gemm(attn_bt.data(), L.wo.data(), attn_proj.data(), 1, d, d, false, false);
        Tensor x2({1, d});
        add_kernel<<<blocks_for(d), 256>>>(x2.data(), x.data(), attn_proj.data(), d);
        CUDA_CHECK_LAST_ERROR();

        Tensor h2({1, d});
        rmsnorm_forward(x2.data(), L.gamma2.data(), h2.data(), 1, d, eps);
        Tensor gate({1, f}), up({1, f});
        gemm(h2.data(), L.wgate.data(), gate.data(), 1, f, d, false, false);
        gemm(h2.data(), L.wup.data(), up.data(), 1, f, d, false, false);
        Tensor act({1, f});
        swiglu_forward(gate.data(), up.data(), act.data(), f);
        Tensor ffn({1, d});
        gemm(act.data(), L.wdown.data(), ffn.data(), 1, d, f, false, false);
        add_kernel<<<blocks_for(d), 256>>>(x.data(), x2.data(), ffn.data(), d);
        CUDA_CHECK_LAST_ERROR();
    }

    Tensor final_h({1, d});
    rmsnorm_forward(x.data(), m_gamma_final.data(), final_h.data(), 1, d, eps);
    gemm(final_h.data(), m_wte.data(), logits_out, 1, m_config.vocab_size, d, false, true);
    CUDA_CHECK_LAST_ERROR();

    cache.pos = pos + 1;
}

std::vector<int> LlamaModel::generate_with_kv_cache(const std::vector<int>& prompt,
                                                    int max_new_tokens,
                                                    const SamplingConfig& cfg,
                                                    std::mt19937& rng) {
    if (prompt.empty()) {
        throw std::invalid_argument("generate_with_kv_cache: prompt must not be empty");
    }
    if (max_new_tokens <= 0) {
        throw std::invalid_argument("generate_with_kv_cache: max_new_tokens must be positive");
    }
    const int n_prompt = static_cast<int>(prompt.size());
    const int total = n_prompt + max_new_tokens;
    ensure_rope_tables(total);

    KVCache cache;
    init_kv_cache(cache, total);

    Tensor logits({static_cast<int64_t>(m_config.vocab_size)});
    std::vector<float> logits_host(static_cast<std::size_t>(m_config.vocab_size));
    std::vector<int> out;
    out.reserve(static_cast<std::size_t>(max_new_tokens));

    for (int i = 0; i < total; ++i) {
        const int token = (i < n_prompt) ? prompt[static_cast<std::size_t>(i)] : out.back();
        decode_step(token, cache, logits.data());
        // Sample only once the whole prompt has been consumed; the logits of
        // the last prompt token predict the first generated token.
        if (i < n_prompt - 1) {
            continue;
        }
        logits_host = logits.copyToHost();
        const int next = sample_from_logits(logits_host.data(), m_config.vocab_size, cfg, rng);
        if (cfg.stop_token >= 0 && next == cfg.stop_token) {
            break;
        }
        out.push_back(next);
        if (static_cast<int>(out.size()) >= max_new_tokens) {
            break;
        }
    }
    return out;
}
