// v2 Phase 3 verification: the KV-cache decode path must reproduce the full
// forward pass exactly (up to FP32 rounding from different GEMM shapes).
//
// For a random token sequence, forward() produces logits (N, vocab) with row
// i = the prediction from tokens[0..i]. Feeding the same tokens one at a time
// through decode_step() + a KV cache must produce the same logits at every
// position. This exercises decode_step, kv_append, the offset RoPE lookup and
// the plain softmax against the verified training path.

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "cuda_utils.cuh"
#include "llm_model.cuh"
#include "tensor.cuh"

int main() {
    std::printf("KV-cache vs full-forward equivalence check\n\n");

    LlamaConfig cfg;
    cfg.n_layers = 3;  // small but representative; decode_step loops all layers
    cfg.d_model = 192;
    cfg.n_heads = 6;
    cfg.d_ff = 512;
    cfg.seq_len = 64;
    cfg.vocab_size = 1024;  // small vocab keeps the logits comparison cheap
    LlamaModel model(cfg);

    std::mt19937 rng(7);
    std::normal_distribution<float> weight(0.0f, 0.05f);
    auto fill = [&weight, &rng](Tensor& t) {
        std::vector<float> h(static_cast<std::size_t>(t.numElements()));
        for (auto& x : h) x = weight(rng);
        t.copyFromHost(h.data());
    };
    auto fillOnes = [](Tensor& t) {
        std::vector<float> h(static_cast<std::size_t>(t.numElements()), 1.0f);
        t.copyFromHost(h.data());
    };
    fill(model.embedding());
    fillOnes(model.final_gamma());
    for (LlamaLayer& L : model.layers()) {
        fillOnes(L.gamma1);
        fillOnes(L.gamma2);
        fill(L.wq);
        fill(L.wk);
        fill(L.wv);
        fill(L.wo);
        fill(L.wgate);
        fill(L.wup);
        fill(L.wdown);
    }

    // forward() always consumes batch * seq_len tokens, so the comparison
    // sequence is exactly one full context window.
    const int N = cfg.seq_len;
    std::uniform_int_distribution<int> tok(0, cfg.vocab_size - 1);
    std::vector<float> tokens(static_cast<std::size_t>(N));
    std::vector<float> targets(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        tokens[static_cast<std::size_t>(i)] = static_cast<float>(tok(rng));
        targets[static_cast<std::size_t>(i)] = static_cast<float>(tok(rng));
    }
    Tensor t_tokens({static_cast<int64_t>(N)});
    Tensor t_targets({static_cast<int64_t>(N)});
    t_tokens.copyFromHost(tokens.data());
    t_targets.copyFromHost(targets.data());

    LlamaActivations act;
    model.forward(t_tokens.data(), t_targets.data(), 1, act);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> full_logits = act.logits.copyToHost();  // (N, vocab)

    // Feed the same tokens through the KV cache, one decode_step at a time.
    const int V = cfg.vocab_size;
    KVCache cache;
    model.init_kv_cache(cache, N);
    Tensor logits({static_cast<int64_t>(V)});
    double max_err = 0.0;
    int worst_pos = -1;
    for (int i = 0; i < N; ++i) {
        model.decode_step(static_cast<int>(tokens[static_cast<std::size_t>(i)]), cache,
                          logits.data());
        CUDA_CHECK(cudaDeviceSynchronize());
        const std::vector<float> step_logits = logits.copyToHost();
        for (int j = 0; j < V; ++j) {
            const double e = std::fabs(static_cast<double>(step_logits[static_cast<std::size_t>(j)]) -
                                       full_logits[static_cast<std::size_t>(i) * V + j]);
            if (e > max_err) {
                max_err = e;
                worst_pos = i;
            }
        }
    }

    std::printf("  positions compared : %d\n", N);
    std::printf("  max |cache - full| : %.3e (at position %d)\n", max_err, worst_pos);
    // The two paths use the same kernels but different GEMM shapes (1-row vs
    // N-row), so FP32 accumulation order differs; 1e-3 absolute on logits of
    // order 10 is far below any behavioural difference.
    const bool ok = max_err < 1e-3;
    std::printf("\n%s\n", ok ? "KV-cache decode matches the full forward." : "MISMATCH");
    return ok ? 0 : 1;
}