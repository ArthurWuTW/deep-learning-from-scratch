// End-to-end TinyStories training + KV-cache autoregressive generation.
//
// Trains the 6-layer Llama-style model (src/llm_model.cu) on the BPE-encoded
// TinyStories corpus (data/train.bin, uint16 token IDs) with AdamW
// (warmup + cosine), periodic validation on data/val.bin, and raw-.bin
// checkpoints in checkpoints/. Training stops once val_loss drops below
// kTargetValLoss (2.2). It then decodes multi-paragraph stories with
// generate_with_kv_cache at temperature 0.8 using top-k / top-p sampling.
//
// Usage: ./build/train_tinystories [max_steps] [eval_interval]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "bpe_data_loader.cuh"
#include "cuda_utils.cuh"
#include "llm_model.cuh"
#include "tensor.cuh"

namespace {

// ---- Model / training configuration ----
constexpr int kBatch = 16;
constexpr int kSeqLen = 256;  // must match LlamaConfig::seq_len
constexpr float kLrPeak = 3e-4f;
constexpr int kWarmup = 500;
constexpr float kWeightDecay = 0.01f;
constexpr float kClipNorm = 1.0f;
constexpr float kInitScale = 0.02f;

constexpr float kTargetValLoss = 2.2f;
constexpr int kDefaultMaxSteps = 60000;
constexpr int kDefaultEvalInterval = 500;
constexpr int kLogInterval = 50;
constexpr int kCheckpointInterval = 2000;
constexpr int kEvalBatches = 64;  // fixed val subset (~262k tokens) per eval

// ---- Generation configuration ----
constexpr float kTemperature = 0.8f;
constexpr int kTopK = 40;
constexpr float kTopP = 0.95f;
constexpr int kGenSamples = 3;
constexpr int kGenTokens = 700;
constexpr int kPromptTokens = 24;
constexpr unsigned kSeed = 20261205u;

// ---- Checkpoint format (all little-endian) ----
//   uint32 magic 'TCKP' | int32 version=1
//   int64  step       | float val_loss
//   int32  n_layers, d_model, n_heads, d_ff, seq_len, vocab_size
//   then, as raw float32 rows: wte, gamma_final, and per layer
//   gamma1, gamma2, wq, wk, wv, wo, wgate, wup, wdown
constexpr uint32_t kCkptMagic = 0x504B4354u;  // 'TCKP'

void writePod(std::ofstream& f, const void* data, std::size_t bytes) {
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!f) {
        std::fprintf(stderr, "FATAL: checkpoint write failed\n");
        std::exit(1);
    }
}

void saveCheckpoint(const std::string& path, LlamaModel& model, long long step, float val_loss) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "FATAL: cannot open %s for writing\n", path.c_str());
        std::exit(1);
    }
    const uint32_t magic = kCkptMagic;
    const int32_t version = 1;
    writePod(f, &magic, sizeof(magic));
    writePod(f, &version, sizeof(version));
    writePod(f, &step, sizeof(step));
    writePod(f, &val_loss, sizeof(val_loss));
    const LlamaConfig& c = model.config();
    const int32_t cfg[6] = {c.n_layers, c.d_model, c.n_heads, c.d_ff, c.seq_len, c.vocab_size};
    writePod(f, cfg, sizeof(cfg));

    // Parameter order is fixed and matches the loader in the verification
    // script; every tensor is dumped row-major as raw float32.
    auto dump = [&f](const Tensor& t) {
        const std::vector<float> h = t.copyToHost();
        writePod(f, h.data(), h.size() * sizeof(float));
    };
    dump(model.embedding());
    dump(model.final_gamma());
    for (const LlamaLayer& L : model.layers()) {
        dump(L.gamma1);
        dump(L.gamma2);
        dump(L.wq);
        dump(L.wk);
        dump(L.wv);
        dump(L.wo);
        dump(L.wgate);
        dump(L.wup);
        dump(L.wdown);
    }
    f.close();
    std::printf("  saved checkpoint %s (step %lld, val_loss %.4f)\n", path.c_str(), step,
                val_loss);
}

// GPT-2 style init: weights ~ N(0, 0.02), RMSNorm gammas = 1.
void initParams(LlamaModel& model, std::mt19937& rng) {
    std::normal_distribution<float> weight(0.0f, kInitScale);
    auto fillNormal = [&weight, &rng](Tensor& t) {
        const std::size_t n = static_cast<std::size_t>(t.numElements());
        std::vector<float> h(n);
        for (auto& x : h) x = weight(rng);
        t.copyFromHost(h.data());
    };
    auto fillOnes = [](Tensor& t) {
        std::vector<float> h(static_cast<std::size_t>(t.numElements()), 1.0f);
        t.copyFromHost(h.data());
    };
    fillNormal(model.embedding());
    fillOnes(model.final_gamma());
    for (LlamaLayer& L : model.layers()) {
        fillOnes(L.gamma1);
        fillOnes(L.gamma2);
        fillNormal(L.wq);
        fillNormal(L.wk);
        fillNormal(L.wv);
        fillNormal(L.wo);
        fillNormal(L.wgate);
        fillNormal(L.wup);
        fillNormal(L.wdown);
    }
}

// Mean cross-entropy over the validation batches. forward() returns the
// batch-mean loss synchronously, so averaging equal-size batches is exact.
float evaluateLoss(LlamaModel& model, const std::vector<BpeSeqBatch>& batches, Tensor& tokens_dev,
                   Tensor& targets_dev) {
    double total = 0.0;
    for (const BpeSeqBatch& b : batches) {
        tokens_dev.copyFromHost(b.tokens.data());
        targets_dev.copyFromHost(b.targets.data());
        const int batch = static_cast<int>(b.tokens.size()) / kSeqLen;
        LlamaActivations act;  // fresh: forward() appends to the activation lists
        total += model.forward(tokens_dev.data(), targets_dev.data(), batch, act);
    }
    return static_cast<float>(total / static_cast<double>(batches.size()));
}

// Seeds a story with a random window of the training text: the model then
// continues an in-distribution story instead of inventing a cold start.
std::vector<int> randomPrompt(const std::vector<float>& train, std::mt19937& rng) {
    const std::size_t max_start = train.size() - kPromptTokens - 1;
    std::uniform_int_distribution<std::size_t> dist(0, max_start);
    const std::size_t start = dist(rng);
    std::vector<int> prompt(kPromptTokens);
    for (int i = 0; i < kPromptTokens; ++i) {
        prompt[static_cast<std::size_t>(i)] = static_cast<int>(train[start + i]);
    }
    return prompt;
}

}  // namespace

int main(int argc, char** argv) {
    int max_steps = kDefaultMaxSteps;
    int eval_interval = kDefaultEvalInterval;
    int log_interval = kLogInterval;
    if (argc > 1) max_steps = std::max(1, std::atoi(argv[1]));
    if (argc > 2) eval_interval = std::max(1, std::atoi(argv[2]));
    if (argc > 3) log_interval = std::max(1, std::atoi(argv[3]));

    const std::string data_dir = DATA_DIR;
    const std::string ckpt_dir = CHECKPOINT_DIR;
    std::printf("Loading data from %s\n", data_dir.c_str());
    const std::vector<float> train = loadBpeTokenFile(data_dir + "/train.bin");
    const std::vector<float> val = loadBpeTokenFile(data_dir + "/val.bin");
    const std::vector<std::string> vocab = loadVocabDecode(data_dir + "/vocab_decode.bin");
    std::printf("train tokens: %zu | val tokens: %zu | vocab: %zu\n", train.size(), val.size(),
                vocab.size());
    if (vocab.size() != 50257) {
        std::fprintf(stderr, "FATAL: vocab size %zu != 50257\n", vocab.size());
        return 1;
    }

    std::mt19937 rng(kSeed);

    LlamaConfig cfg;
    cfg.n_layers = 6;
    cfg.d_model = 384;
    cfg.n_heads = 6;
    cfg.d_ff = 1024;
    cfg.seq_len = kSeqLen;
    cfg.vocab_size = 50257;
    LlamaModel model(cfg);
    std::printf("Model: %d layers, d_model=%d, heads=%d, d_ff=%d, seq=%d, vocab=%d\n",
                cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.seq_len, cfg.vocab_size);
    std::printf("Parameters: %lld (%.1fM)\n\n", model.num_parameters(),
                model.num_parameters() / 1e6);
    initParams(model, rng);

    // Fixed device buffers for batch upload; forward() consumes device IDs.
    Tensor tokens_dev({static_cast<int64_t>(kBatch) * kSeqLen});
    Tensor targets_dev({static_cast<int64_t>(kBatch) * kSeqLen});

    // Deterministic validation subset: the first kEvalBatches tiled batches.
    const std::vector<BpeSeqBatch> all_val = makeBpeValidationBatches(val, kBatch, kSeqLen);
    const std::vector<BpeSeqBatch> val_batches(all_val.begin(),
                                               all_val.begin() +
                                                   std::min<std::size_t>(
                                                       kEvalBatches, all_val.size()));
    std::printf("Validation: %zu of %zu batches (%zu tokens)\n\n", val_batches.size(),
                all_val.size(), val_batches.size() * kBatch * kSeqLen);

    float val_loss = evaluateLoss(model, val_batches, tokens_dev, targets_dev);
    std::printf("step %6d | val_loss = %.4f\n", 0, val_loss);

    bool reached = val_loss < kTargetValLoss;
    double train_loss_ema = -1.0;
    long long step = 0;
    const auto t_start = std::chrono::steady_clock::now();

    while (step < max_steps && !reached) {
        const BpeSeqBatch batch = sampleBpeBatch(train, kBatch, kSeqLen, rng);
        tokens_dev.copyFromHost(batch.tokens.data());
        targets_dev.copyFromHost(batch.targets.data());

        model.zero_grads();
        LlamaActivations act;  // fresh every step: forward() appends per layer
        const float loss = model.forward(tokens_dev.data(), targets_dev.data(), kBatch, act);
        model.backward(act, 1.0f);
        model.clip_grad_norm(kClipNorm);
        model.adamw_step_all(kLrPeak, kWarmup, max_steps, step, kWeightDecay);
        ++step;

        if (train_loss_ema < 0.0) {
            train_loss_ema = loss;
        } else {
            train_loss_ema = 0.99 * train_loss_ema + 0.01 * loss;
        }
        if (step % log_interval == 0) {
            std::printf("step %6d | train_loss = %.4f (ema %.4f)\n", step, loss, train_loss_ema);
        }
        if (step % eval_interval == 0) {
            val_loss = evaluateLoss(model, val_batches, tokens_dev, targets_dev);
            std::printf("step %6d | val_loss   = %.4f%s\n", step, val_loss,
                        val_loss < kTargetValLoss ? "   <-- target reached" : "");
            if (val_loss < kTargetValLoss) {
                reached = true;
                saveCheckpoint(ckpt_dir + "/best.bin", model, step, val_loss);
            }
        }
        if (!reached && step % kCheckpointInterval == 0) {
            saveCheckpoint(ckpt_dir + "/step_" + std::to_string(step) + ".bin", model, step,
                           val_loss);
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    std::printf("\nTraining finished after %lld step(s) in %.1f s (%.1f ms/step).\n", step,
                elapsed, elapsed * 1000.0 / static_cast<double>(step));
    std::printf("Final val_loss = %.4f | target < %.1f : %s\n", val_loss, kTargetValLoss,
                reached ? "REACHED" : "NOT reached");
    if (!reached) {
        saveCheckpoint(ckpt_dir + "/final.bin", model, step, val_loss);
    }

    // ---- KV-cache autoregressive generation ----
    std::printf("\nGenerating TinyStories with the KV cache (temperature=%.1f, top_k=%d, "
                "top_p=%.2f, max %d new tokens)...\n",
                kTemperature, kTopK, kTopP, kGenTokens);
    SamplingConfig sampling;
    sampling.temperature = kTemperature;
    sampling.top_k = kTopK;
    sampling.top_p = kTopP;
    sampling.stop_token = 50256;  // <|endoftext|>

    for (int s = 0; s < kGenSamples; ++s) {
        const std::vector<int> prompt = randomPrompt(train, rng);
        const std::vector<int> generated =
            model.generate_with_kv_cache(prompt, kGenTokens, sampling, rng);

        std::vector<float> full(static_cast<std::size_t>(prompt.size() + generated.size()));
        for (std::size_t i = 0; i < prompt.size(); ++i) full[i] = static_cast<float>(prompt[i]);
        for (std::size_t i = 0; i < generated.size(); ++i) {
            full[prompt.size() + i] = static_cast<float>(generated[i]);
        }
        const std::string text = decodeTokenIds(vocab, full);

        std::printf("\n===== Story %d (%zu tokens generated) =====\n", s + 1, generated.size());
        std::printf("%s\n", text.c_str());
    }

    return reached ? 0 : 1;
}