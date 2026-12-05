// v2 Phase 2 smoke test: assemble the 6-layer Llama-style model, run a forward
// and backward pass, and check the loss and gradients are sane. The full
// PyTorch golden comparison is added once this runs end to end.

#include <cmath>
#include <functional>
#include <cstdio>
#include <random>
#include <vector>

#include "cuda_utils.cuh"
#include "llm_model.cuh"
#include "tensor.cuh"

namespace {

void fill_random(std::vector<float>& v, float scale, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, scale);
    for (float& x : v) x = dist(rng);
}

// Report the largest and smallest |gradient| over a tensor, plus a NaN check.
void inspect(const char* name, const Tensor& t) {
    const std::vector<float> h = t.copyToHost();
    double max_abs = 0.0, min_abs = 1e300;
    int nan_count = 0;
    for (float v : h) {
        if (!std::isfinite(v)) {
            ++nan_count;
            continue;
        }
        const double a = std::fabs(static_cast<double>(v));
        if (a > max_abs) max_abs = a;
        if (a < min_abs) min_abs = a;
    }
    std::printf("  %-28s max|g| = %10.4e   min|g| = %10.4e   nonfinite = %d\n", name, max_abs,
                min_abs < 1e299 ? min_abs : 0.0, nan_count);
}

}  // namespace

int main() {
    LlamaConfig cfg;
    std::printf("Building Llama-style model: %d layers, d_model=%d, heads=%d, d_ff=%d, "
                "seq=%d, vocab=%d\n",
                cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.seq_len, cfg.vocab_size);

    LlamaModel model(cfg);
    std::printf("Parameters: %lld (%.1fM)\n", model.num_parameters(),
                model.num_parameters() / 1e6);

    // Initialise weights at a scale that keeps activations bounded.
    std::mt19937 rng(1234);
    {
        Tensor& emb = model.embedding();
        std::vector<float> h(static_cast<std::size_t>(emb.numElements()));
        fill_random(h, 0.02f, rng);
        emb.copyFromHost(h.data());
    }
    for (auto& L : model.layers()) {
        for (Tensor* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.wgate, &L.wup, &L.wdown}) {
            std::vector<float> h(static_cast<std::size_t>(w->numElements()));
            fill_random(h, 0.02f, rng);
            w->copyFromHost(h.data());
        }
        for (Tensor* g : {&L.gamma1, &L.gamma2}) {
            std::vector<float> h(static_cast<std::size_t>(g->numElements()), 1.0f);
            g->copyFromHost(h.data());
        }
    }
    {
        std::vector<float> h(static_cast<std::size_t>(model.final_gamma().numElements()), 1.0f);
        model.final_gamma().copyFromHost(h.data());
    }

    // A small batch keeps the (N, vocab) cross-entropy buffer manageable.
    const int batch = 2;
    const int seq = cfg.seq_len;
    std::vector<float> tokens(static_cast<std::size_t>(batch) * seq);
    std::vector<float> targets(tokens.size());
    std::uniform_int_distribution<int> tok(0, cfg.vocab_size - 1);
    for (float& t : tokens) t = static_cast<float>(tok(rng));
    for (float& t : targets) t = static_cast<float>(tok(rng));

    Tensor t_tokens({static_cast<int64_t>(tokens.size())});
    Tensor t_targets({static_cast<int64_t>(targets.size())});
    t_tokens.copyFromHost(tokens.data());
    t_targets.copyFromHost(targets.data());

    std::printf("\nForward pass (batch=%d, seq=%d)...\n", batch, seq);
    model.zero_grads();
    LlamaActivations act;
    const float loss = model.forward(t_tokens.data(), t_targets.data(), batch, act);
    std::printf("  loss = %.6f   (ln(%d) = %.6f for uniform logits)\n", loss, cfg.vocab_size,
                std::log(static_cast<float>(cfg.vocab_size)));

    std::printf("\nBackward pass...\n");
    model.backward(act, 1.0f / static_cast<float>(tokens.size()));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::printf("\nGradient magnitudes:\n");
    inspect("embedding (tied)", model.embedding_grad());
    inspect("final_gamma", model.final_gamma_grad());
    inspect("layer0.wq", model.grads()[0].d_wq);
    inspect("layer0.wgate", model.grads()[0].d_wgate);
    inspect("layer5.wdown", model.grads()[5].d_wdown);
    inspect("layer5.gamma1", model.grads()[5].d_gamma1);

    std::printf("\nGradient clipping...\n");
    const float norm = model.clip_grad_norm(1.0f);
    std::printf("  pre-clip global L2 norm = %.6f\n", norm);

    std::printf("\nOne AdamW step (warmup 10, total 100, step 0)...\n");
    const float lr = model.adamw_step_all(3e-4f, 10, 100, 0, 0.01f);
    std::printf("  lr used = %.6e\n", lr);

    std::printf("\nSmoke test completed without errors.\n");
    return 0;
}