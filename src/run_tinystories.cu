// Runtime inference for the trained TinyStories model.
//
// Loads a raw-.bin checkpoint written by train_tinystories (magic 'TCKP',
// see saveCheckpoint() there), rebuilds the LlamaModel from the stored
// config, and generates stories with the KV cache (temperature / top-k /
// top-p sampling).
//
// The prompt is either --tokens (comma-separated token IDs, e.g. produced by
// scripts/run_tinystories.py) or, by default, a random window of
// data/train.bin so the model continues an in-distribution story instead of
// inventing a cold start.
//
// Usage: ./build/run_tinystories [options]

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bpe_data_loader.cuh"
#include "llm_model.cuh"

namespace {

// ---- Checkpoint format (must match train_tinystories.cu) ----
//   uint32 magic 'TCKP' | int32 version=1
//   int64  step       | float val_loss
//   int32  n_layers, d_model, n_heads, d_ff, seq_len, vocab_size
//   then, as raw float32 rows: wte, gamma_final, and per layer
//   gamma1, gamma2, wq, wk, wv, wo, wgate, wup, wdown
constexpr uint32_t kCkptMagic = 0x504B4354u;  // 'TCKP'
constexpr int kCkptVersion = 1;

constexpr int kPromptTokens = 24;  // random prompt window when --tokens is absent

// Defaults mirror the training script's generation config.
constexpr float kTemperature = 0.8f;
constexpr int kTopK = 40;
constexpr float kTopP = 0.95f;
constexpr int kMaxNewTokens = 300;
constexpr int kStopToken = 50256;  // <|endoftext|>

void fatal(const std::string& msg) {
    std::fprintf(stderr, "FATAL: %s\n", msg.c_str());
    std::exit(1);
}

void printUsage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "\n"
        "  --ckpt <path>       checkpoint to load (default: checkpoints/best.bin)\n"
        "  --tokens <ids>      prompt token IDs, comma-separated (default: a random\n"
        "                      window of data/train.bin)\n"
        "  --temperature <t>   sampling temperature, <= 0 for greedy (default 0.8)\n"
        "  --top-k <k>         top-k filtering, 0 disables (default 40)\n"
        "  --top-p <p>         nucleus sampling, >= 1 disables (default 0.95)\n"
        "  --max-tokens <n>    max new tokens per story (default 300)\n"
        "  --samples <n>       number of stories to generate (default 1)\n"
        "  --seed <s>          RNG seed (default: time-based)\n"
        "  -h, --help          this message\n",
        argv0);
}

template <typename T>
bool readPod(std::ifstream& f, T& value) {
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(f);
}

// Reads the header and returns the config; weights are loaded separately so
// the model can be constructed in place (it owns device memory).
LlamaConfig readCkptHeader(const std::string& path, long long& step, float& val_loss) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fatal("cannot open checkpoint " + path);
    }
    uint32_t magic = 0;
    int32_t version = 0;
    int32_t cfg[6] = {0, 0, 0, 0, 0, 0};
    if (!readPod(f, magic) || magic != kCkptMagic) {
        fatal("not a TinyStories checkpoint (bad magic): " + path);
    }
    if (!readPod(f, version) || version != kCkptVersion) {
        fatal("unsupported checkpoint version " + std::to_string(version) + ": " + path);
    }
    if (!readPod(f, step) || !readPod(f, val_loss)) {
        fatal("truncated checkpoint header: " + path);
    }
    for (int32_t& v : cfg) {
        if (!readPod(f, v)) {
            fatal("truncated checkpoint header: " + path);
        }
    }
    LlamaConfig config;
    config.n_layers = cfg[0];
    config.d_model = cfg[1];
    config.n_heads = cfg[2];
    config.d_ff = cfg[3];
    config.seq_len = cfg[4];
    config.vocab_size = cfg[5];
    return config;
}

// Streams the parameter tensors (row-major float32, fixed order) from the
// checkpoint into the already-constructed model.
void loadCkptWeights(const std::string& path, LlamaModel& model) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fatal("cannot open checkpoint " + path);
    }
    // Skip the header (same fields as readCkptHeader).
    uint32_t magic;
    int32_t version, cfg[6];
    long long step;
    float val_loss;
    f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    f.read(reinterpret_cast<char*>(&version), sizeof(version));
    f.read(reinterpret_cast<char*>(&step), sizeof(step));
    f.read(reinterpret_cast<char*>(&val_loss), sizeof(val_loss));
    f.read(reinterpret_cast<char*>(cfg), sizeof(cfg));
    if (!f) {
        fatal("truncated checkpoint header: " + path);
    }

    const long long n_params = model.num_parameters();
    std::vector<float> params(static_cast<std::size_t>(n_params));
    f.read(reinterpret_cast<char*>(params.data()),
           static_cast<std::streamsize>(n_params * sizeof(float)));
    if (!f) {
        fatal("truncated checkpoint weights (expected " + std::to_string(n_params) +
              " floats): " + path);
    }

    std::size_t off = 0;
    auto load = [&params, &off](Tensor& t) {
        const std::size_t n = static_cast<std::size_t>(t.numElements());
        if (off + n > params.size()) {
            fatal("checkpoint weight count mismatch");
        }
        t.copyFromHost(params.data() + off);
        off += n;
    };
    load(model.embedding());
    load(model.final_gamma());
    for (LlamaLayer& L : model.layers()) {
        load(L.gamma1);
        load(L.gamma2);
        load(L.wq);
        load(L.wk);
        load(L.wv);
        load(L.wo);
        load(L.wgate);
        load(L.wup);
        load(L.wdown);
    }
    if (off != params.size()) {
        fatal("trailing bytes after checkpoint weights: " + path);
    }
}

std::vector<int> parseTokenList(const std::string& text) {
    std::vector<int> ids;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            continue;
        }
        ids.push_back(std::atoi(item.c_str()));
    }
    return ids;
}

// Seeds a story with a random window of the training text (same idea as the
// trainer's randomPrompt): the model then continues an in-distribution story.
std::vector<int> randomPrompt(const std::vector<float>& train, std::mt19937& rng) {
    if (train.size() <= static_cast<std::size_t>(kPromptTokens)) {
        fatal("data/train.bin is too small for a random prompt");
    }
    const std::size_t max_start = train.size() - kPromptTokens - 1;
    std::uniform_int_distribution<std::size_t> dist(0, max_start);
    const std::size_t start = dist(rng);
    std::vector<int> prompt(kPromptTokens);
    for (int i = 0; i < kPromptTokens; ++i) {
        prompt[static_cast<std::size_t>(i)] = static_cast<int>(train[start + static_cast<std::size_t>(i)]);
    }
    return prompt;
}

}  // namespace

int main(int argc, char** argv) {
    std::string ckpt = std::string(CHECKPOINT_DIR) + "/best.bin";
    std::vector<int> prompt;
    bool have_prompt = false;
    float temperature = kTemperature;
    int top_k = kTopK;
    float top_p = kTopP;
    int max_tokens = kMaxNewTokens;
    int samples = 1;
    unsigned seed = static_cast<unsigned>(
        std::chrono::steady_clock::now().time_since_epoch().count());

    auto need = [&argc, &argv](int& i) -> std::string {
        if (i + 1 >= argc) {
            fatal(std::string("missing value for ") + argv[i]);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ckpt") {
            ckpt = need(i);
        } else if (a == "--tokens") {
            prompt = parseTokenList(need(i));
            if (prompt.empty()) {
                fatal("--tokens produced no token IDs");
            }
            have_prompt = true;
        } else if (a == "--temperature") {
            temperature = static_cast<float>(std::atof(need(i).c_str()));
        } else if (a == "--top-k") {
            top_k = std::atoi(need(i).c_str());
        } else if (a == "--top-p") {
            top_p = static_cast<float>(std::atof(need(i).c_str()));
        } else if (a == "--max-tokens") {
            max_tokens = std::atoi(need(i).c_str());
        } else if (a == "--samples") {
            samples = std::atoi(need(i).c_str());
        } else if (a == "--seed") {
            seed = static_cast<unsigned>(std::strtoul(need(i).c_str(), nullptr, 10));
        } else if (a == "-h" || a == "--help") {
            printUsage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            printUsage(argv[0]);
            return 1;
        }
    }
    if (max_tokens < 1 || samples < 1) {
        fatal("--max-tokens and --samples must be positive");
    }

    try {
        // ---- model + checkpoint ----
        long long step = 0;
        float val_loss = 0.0f;
        const LlamaConfig config = readCkptHeader(ckpt, step, val_loss);
        LlamaModel model(config);
        loadCkptWeights(ckpt, model);
        std::printf("Checkpoint: %s (step %lld, val_loss %.4f)\n", ckpt.c_str(), step,
                    val_loss);
        std::printf("Model: %d layers, d_model=%d, heads=%d, d_ff=%d, seq=%d, vocab=%d "
                    "(%.1fM params)\n",
                    config.n_layers, config.d_model, config.n_heads, config.d_ff,
                    config.seq_len, config.vocab_size, model.num_parameters() / 1e6);

        // ---- vocabulary for decoding ----
        const std::string data_dir = DATA_DIR;
        const std::vector<std::string> vocab = loadVocabDecode(data_dir + "/vocab_decode.bin");
        if (static_cast<int>(vocab.size()) != config.vocab_size) {
            fatal("vocab size " + std::to_string(vocab.size()) + " != checkpoint vocab " +
                  std::to_string(config.vocab_size));
        }

        // ---- prompt ----
        std::mt19937 prompt_rng(seed);
        if (!have_prompt) {
            const std::vector<float> train = loadBpeTokenFile(data_dir + "/train.bin");
            prompt = randomPrompt(train, prompt_rng);
            std::printf("Prompt: random window of train.bin (%d tokens)\n", kPromptTokens);
        }
        for (const int id : prompt) {
            if (id < 0 || id >= config.vocab_size) {
                fatal("token ID " + std::to_string(id) + " out of range [0, " +
                      std::to_string(config.vocab_size) + ")");
            }
        }
        {
            std::vector<float> as_float(prompt.begin(), prompt.end());
            const std::string prompt_text = decodeTokenIds(vocab, as_float);
            std::printf("Prompt text: %s\n", prompt_text.c_str());
        }

        // ---- generation ----
        SamplingConfig sampling;
        sampling.temperature = temperature;
        sampling.top_k = top_k;
        sampling.top_p = top_p;
        sampling.stop_token = kStopToken;
        std::printf("Sampling: temperature=%.2f, top_k=%d, top_p=%.2f, max %d new tokens, "
                    "%d sample(s), seed %u\n\n",
                    temperature, top_k, top_p, max_tokens, samples, seed);

        std::mt19937 rng(seed);
        for (int s = 0; s < samples; ++s) {
            const std::vector<int> generated =
                model.generate_with_kv_cache(prompt, max_tokens, sampling, rng);

            std::vector<float> full(static_cast<std::size_t>(prompt.size() + generated.size()));
            for (std::size_t i = 0; i < prompt.size(); ++i) {
                full[i] = static_cast<float>(prompt[i]);
            }
            for (std::size_t i = 0; i < generated.size(); ++i) {
                full[prompt.size() + i] = static_cast<float>(generated[i]);
            }
            const std::string text = decodeTokenIds(vocab, full);

            std::printf("===== Story %d (%zu new tokens) =====\n", s + 1, generated.size());
            std::fflush(stdout);
            std::printf("%s\n", text.c_str());
            std::fflush(stdout);
        }
    } catch (const std::exception& e) {
        fatal(e.what());
    }
    return 0;
}