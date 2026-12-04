// End-to-end TinyShakespeare training + autoregressive generation.
//
// Trains the 2-layer Pre-LN transformer on character-level
// TinyShakespeare with AdamW (batch_size=32, seq_len=64, lr=1e-3), evaluates the
// validation loss every kEvalInterval steps, and stops once it drops below
// kTargetValLoss (1.6). It then samples Shakespeare-style text at temperature=0.8.
//
// Usage: ./build/train_shakespeare [max_steps] [eval_interval]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "adamw.cuh"
#include "cuda_utils.cuh"
#include "data_loader.cuh"
#include "tensor.cuh"
#include "transformer.cuh"

namespace {

// ---- Model / training configuration ----
constexpr int kVocab = 65;
constexpr int kChannels = 96;
constexpr int kHeads = 6;
constexpr int kSeqLen = 64;
constexpr int kLayers = 2;
constexpr int kMlpRatio = 4;
constexpr int kBatch = 32;
constexpr float kLr = 1e-3f;
constexpr float kBeta1 = 0.9f;
constexpr float kBeta2 = 0.999f;
constexpr float kAdamwEps = 1e-8f;
constexpr float kWeightDecay = 0.1f;

constexpr float kTargetValLoss = 1.6f;
constexpr int kDefaultMaxSteps = 40000;
constexpr int kDefaultEvalInterval = 200;
constexpr int kLogInterval = 50;

constexpr float kTemperature = 0.8f;
constexpr int kGenSamples = 3;
constexpr int kGenTokens = 600;
constexpr unsigned kSeed = 1337u;

// ---- Parameter bookkeeping ----

struct ParamRef {
    Tensor* p;
    Tensor* g;
};

// Collects all 29 (parameter, gradient) pairs in a stable order.
std::vector<ParamRef> collectParams(Transformer& model) {
    std::vector<ParamRef> params;
    const int L = model.layers();
    params.push_back({&model.emb(), &model.grad_emb()});
    params.push_back({&model.pos(), &model.grad_pos()});
    params.push_back({&model.lnf_gamma(), &model.grad_lnf_gamma()});
    params.push_back({&model.lnf_beta(), &model.grad_lnf_beta()});
    params.push_back({&model.Whead(), &model.grad_Whead()});
    for (int l = 0; l < L; ++l) {
        params.push_back({&model.ln1_gamma(l), &model.grad_ln1_gamma(l)});
        params.push_back({&model.ln1_beta(l), &model.grad_ln1_beta(l)});
        params.push_back({&model.Wq(l), &model.grad_Wq(l)});
        params.push_back({&model.Wk(l), &model.grad_Wk(l)});
        params.push_back({&model.Wv(l), &model.grad_Wv(l)});
        params.push_back({&model.Wo(l), &model.grad_Wo(l)});
        params.push_back({&model.ln2_gamma(l), &model.grad_ln2_gamma(l)});
        params.push_back({&model.ln2_beta(l), &model.grad_ln2_beta(l)});
        params.push_back({&model.W1(l), &model.grad_W1(l)});
        params.push_back({&model.b1(l), &model.grad_b1(l)});
        params.push_back({&model.W2(l), &model.grad_W2(l)});
        params.push_back({&model.b2(l), &model.grad_b2(l)});
    }
    return params;
}

Tensor zerosLike(const Tensor& t) {
    std::vector<int64_t> shape(static_cast<std::size_t>(t.ndim()));
    for (int i = 0; i < t.ndim(); ++i) {
        shape[static_cast<std::size_t>(i)] = t.dim(i);
    }
    Tensor z(std::move(shape));
    z.zero();
    return z;
}

// GPT-2 style initialization: weights ~ N(0, 0.02), LayerNorm gamma = 1,
// LayerNorm beta / biases = 0.
void initParams(Transformer& model, std::mt19937& rng) {
    std::normal_distribution<float> weight(0.0f, 0.02f);
    auto fillNormal = [&](Tensor& t) {
        const std::size_t n = static_cast<std::size_t>(t.numElements());
        std::vector<float> h(n);
        for (auto& x : h) {
            x = weight(rng);
        }
        t.copyFromHost(h.data());
    };
    auto fillOnes = [&](Tensor& t) {
        const std::size_t n = static_cast<std::size_t>(t.numElements());
        std::vector<float> h(n, 1.0f);
        t.copyFromHost(h.data());
    };
    auto fillZeros = [&](Tensor& t) { t.zero(); };

    fillNormal(model.emb());
    fillNormal(model.pos());
    fillOnes(model.lnf_gamma());
    fillZeros(model.lnf_beta());
    fillNormal(model.Whead());
    for (int l = 0; l < model.layers(); ++l) {
        fillOnes(model.ln1_gamma(l));
        fillZeros(model.ln1_beta(l));
        fillNormal(model.Wq(l));
        fillNormal(model.Wk(l));
        fillNormal(model.Wv(l));
        fillNormal(model.Wo(l));
        fillOnes(model.ln2_gamma(l));
        fillZeros(model.ln2_beta(l));
        fillNormal(model.W1(l));
        fillZeros(model.b1(l));
        fillNormal(model.W2(l));
        fillZeros(model.b2(l));
    }
}

// ---- AdamW optimizer state (persistent first/second moments per parameter) ----

struct OptimState {
    std::vector<Tensor> m;
    std::vector<Tensor> v;
};

OptimState makeOptimState(const std::vector<ParamRef>& params) {
    OptimState s;
    s.m.reserve(params.size());
    s.v.reserve(params.size());
    for (const auto& pr : params) {
        s.m.push_back(zerosLike(*pr.p));
        s.v.push_back(zerosLike(*pr.p));
    }
    return s;
}

void optimizerStep(const std::vector<ParamRef>& params, OptimState& state, long long step) {
    for (std::size_t i = 0; i < params.size(); ++i) {
        adamw_step(params[i].p->data(), params[i].g->data(), state.m[i].data(), state.v[i].data(),
                   static_cast<int>(params[i].p->numElements()), kLr, kBeta1, kBeta2, kAdamwEps,
                   kWeightDecay, step);
    }
}

// ---- Validation ----

// Mean cross-entropy over all validation batches. Each forward() already returns
// the batch-mean loss synchronously, so averaging the per-batch losses (equal
// token counts) gives the overall validation loss.
float evaluateLoss(Transformer& model, const std::vector<SeqBatch>& batches) {
    double total = 0.0;
    for (const auto& b : batches) {
        total += model.forward(b.tokens.data(), b.targets.data(), kBatch);
    }
    return static_cast<float>(total / static_cast<float>(batches.size()));
}

// ---- Autoregressive generation ----

// Samples one token from a logits vector via softmax(logits / temperature).
int sampleToken(const float* logits, int vocab, float temperature, std::mt19937& rng) {
    float maxv = logits[0];
    for (int i = 1; i < vocab; ++i) {
        maxv = std::max(maxv, logits[i]);
    }
    std::vector<double> probs(static_cast<std::size_t>(vocab));
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        probs[static_cast<std::size_t>(i)] = std::exp((logits[i] - maxv) / temperature);
        sum += probs[static_cast<std::size_t>(i)];
    }
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng);
    double c = 0.0;
    for (int i = 0; i < vocab; ++i) {
        c += probs[static_cast<std::size_t>(i)] / sum;
        if (r < c) {
            return i;
        }
    }
    return vocab - 1;
}

void generate(Transformer& model, const std::vector<std::string>& vocab,
              const std::vector<float>& seedData, std::mt19937& rng) {
    const int T = kSeqLen;
    const int V = static_cast<int>(vocab.size());
    std::vector<float> dummyTargets(static_cast<std::size_t>(T), 0.0f);  // ignored
    std::vector<float> tokens(static_cast<std::size_t>(T));

    for (int s = 0; s < kGenSamples; ++s) {
        // Seed the context with a random window from the training text.
        const std::size_t max_start = seedData.size() - static_cast<std::size_t>(T) - 1;
        std::uniform_int_distribution<std::size_t> dist(0, max_start);
        const std::size_t start = dist(rng);
        for (int t = 0; t < T; ++t) {
            tokens[static_cast<std::size_t>(t)] = seedData[start + static_cast<std::size_t>(t)];
        }

        std::string out;
        out.reserve(static_cast<std::size_t>(kGenTokens));
        for (int i = 0; i < kGenTokens; ++i) {
            model.forward(tokens.data(), dummyTargets.data(), 1);
            const std::vector<float> logits = model.logits().copyToHost();  // (1, T, V)
            const float* last = logits.data() + static_cast<std::size_t>(T - 1) * V;
            const int next = sampleToken(last, V, kTemperature, rng);
            out += vocab[static_cast<std::size_t>(next)];
            // Slide the context window forward by one token.
            tokens.erase(tokens.begin());
            tokens.push_back(static_cast<float>(next));
        }

        std::printf("\n===== Sample %d (temperature=%.1f) =====\n", s + 1, kTemperature);
        std::printf("%s\n", out.c_str());
    }
}

}  // namespace

int main(int argc, char** argv) {
    int max_steps = kDefaultMaxSteps;
    int eval_interval = kDefaultEvalInterval;
    if (argc > 1) {
        max_steps = std::max(1, std::atoi(argv[1]));
    }
    if (argc > 2) {
        eval_interval = std::max(1, std::atoi(argv[2]));
    }

    const std::string data_dir = DATA_DIR;
    std::printf("Loading data from %s\n", data_dir.c_str());
    const std::vector<float> train = loadTokenFile(data_dir + "/train.bin");
    const std::vector<float> val = loadTokenFile(data_dir + "/val.bin");
    const std::vector<std::string> vocab = loadVocab(data_dir + "/vocab.txt");
    std::printf("train tokens: %zu | val tokens: %zu | vocab: %zu\n", train.size(), val.size(),
                vocab.size());

    if (static_cast<int>(vocab.size()) != kVocab) {
        std::fprintf(stderr, "FATAL: vocab size %zu != expected %d\n", vocab.size(), kVocab);
        return 1;
    }

    std::mt19937 rng(kSeed);

    TransformerConfig cfg;
    cfg.vocab = kVocab;
    cfg.channels = kChannels;
    cfg.heads = kHeads;
    cfg.seq_len = kSeqLen;
    cfg.layers = kLayers;
    cfg.mlp_ratio = kMlpRatio;
    cfg.eps = 1e-5f;
    Transformer model(cfg);

    initParams(model, rng);
    const std::vector<ParamRef> params = collectParams(model);
    OptimState optim = makeOptimState(params);
    std::printf("Model: %d layers, %d channels, %d heads, seq=%d, batch=%d | params: %zu tensors\n",
                kLayers, kChannels, kHeads, kSeqLen, kBatch, params.size());

    const std::vector<SeqBatch> val_batches = makeValidationBatches(val, kBatch, kSeqLen);
    std::printf("Validation batches: %zu\n\n", val_batches.size());

    float val_loss = evaluateLoss(model, val_batches);
    std::printf("step %6d | val_loss = %.4f\n", 0, val_loss);

    bool reached = val_loss < kTargetValLoss;
    double train_loss_ema = -1.0;
    long long step = 0;
    const auto t_start = std::chrono::steady_clock::now();

    while (step < max_steps && !reached) {
        const SeqBatch batch = sampleRandomBatch(train, kBatch, kSeqLen, rng);
        const float loss = model.forward(batch.tokens.data(), batch.targets.data(), kBatch);
        model.backward();
        ++step;
        optimizerStep(params, optim, step);

        if (train_loss_ema < 0.0) {
            train_loss_ema = loss;
        } else {
            train_loss_ema = 0.99 * train_loss_ema + 0.01 * loss;
        }

        if (step % kLogInterval == 0) {
            std::printf("step %6d | train_loss(ema) = %.4f\n", step, train_loss_ema);
        }
        if (step % eval_interval == 0) {
            val_loss = evaluateLoss(model, val_batches);
            std::printf("step %6d | val_loss   = %.4f%s\n", step, val_loss,
                        val_loss < kTargetValLoss ? "   <-- target reached" : "");
            if (val_loss < kTargetValLoss) {
                reached = true;
            }
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    std::printf("\nTraining finished after %lld step(s) in %.1f s (%.1f ms/step).\n", step, elapsed,
                elapsed * 1000.0 / static_cast<double>(step));
    std::printf("Final val_loss = %.4f | target < %.1f : %s\n", val_loss, kTargetValLoss,
                reached ? "REACHED" : "NOT reached");

    std::printf("\nGenerating Shakespeare-style text (temperature=%.1f)...\n", kTemperature);
    generate(model, vocab, train, rng);

    return reached ? 0 : 1;
}