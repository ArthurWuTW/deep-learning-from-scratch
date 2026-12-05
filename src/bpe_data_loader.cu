#include "bpe_data_loader.cuh"

#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

// Loads a uint16 token stream into FP32 token IDs. Token IDs below 50257 are
// exactly representable in FP32, so the conversion is lossless.
std::vector<float> loadBpeTokenFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("loadBpeTokenFile: cannot open " + path);
    }
    const std::streamsize bytes = f.tellg();
    if (bytes <= 0 || bytes % sizeof(uint16_t) != 0) {
        throw std::runtime_error("loadBpeTokenFile: " + path + " is not a uint16 stream");
    }
    f.seekg(0, std::ios::beg);
    const std::streamsize count = bytes / sizeof(uint16_t);
    std::vector<uint16_t> raw(static_cast<std::size_t>(count));
    f.read(reinterpret_cast<char*>(raw.data()), bytes);
    if (!f) {
        throw std::runtime_error("loadBpeTokenFile: short read on " + path);
    }
    std::vector<float> out(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < raw.size(); ++i) {
        out[i] = static_cast<float>(raw[i]);
    }
    return out;
}

// Parses the (uint16 byte_len, bytes) table written by prepare_tinystories.py.
std::vector<std::string> loadVocabDecode(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("loadVocabDecode: cannot open " + path);
    }
    uint32_t vocab_size = 0;
    f.read(reinterpret_cast<char*>(&vocab_size), sizeof(vocab_size));
    if (!f) {
        throw std::runtime_error("loadVocabDecode: missing vocab_size header");
    }
    std::vector<std::string> vocab;
    vocab.reserve(vocab_size);
    for (uint32_t id = 0; id < vocab_size; ++id) {
        uint16_t len = 0;
        f.read(reinterpret_cast<char*>(&len), sizeof(len));
        if (!f) {
            throw std::runtime_error("loadVocabDecode: truncated entry at id " +
                                     std::to_string(id));
        }
        std::string text(static_cast<std::size_t>(len), '\0');
        if (len > 0) {
            f.read(text.data(), len);
            if (!f) {
                throw std::runtime_error("loadVocabDecode: truncated bytes at id " +
                                         std::to_string(id));
            }
        }
        vocab.push_back(std::move(text));
    }
    // The table must be fully consumed; trailing bytes mean a format mismatch.
    char extra;
    if (f.get(extra)) {
        throw std::runtime_error("loadVocabDecode: trailing bytes after the table");
    }
    return vocab;
}

std::string decodeTokenIds(const std::vector<std::string>& vocab,
                           const std::vector<float>& ids) {
    std::string out;
    out.reserve(ids.size() * 4);
    for (float id : ids) {
        const long long i = static_cast<long long>(id);
        if (i >= 0 && i < static_cast<long long>(vocab.size())) {
            out += vocab[static_cast<std::size_t>(i)];
        } else {
            // Generation loops print partial output; an unknown ID must not
            // abort the run.
            out += "�";
        }
    }
    return out;
}

BpeSeqBatch sampleBpeBatch(const std::vector<float>& data, int batch, int seq,
                           std::mt19937& rng) {
    if (data.size() <= static_cast<std::size_t>(seq)) {
        throw std::runtime_error("sampleBpeBatch: corpus shorter than seq_len");
    }
    // The last usable start leaves room for the target of the final position.
    const std::size_t max_start = data.size() - static_cast<std::size_t>(seq) - 1;
    std::uniform_int_distribution<std::size_t> dist(0, max_start);

    BpeSeqBatch out;
    out.tokens.resize(static_cast<std::size_t>(batch) * seq);
    out.targets.resize(static_cast<std::size_t>(batch) * seq);
    for (int b = 0; b < batch; ++b) {
        const std::size_t start = dist(rng);
        for (int t = 0; t < seq; ++t) {
            out.tokens[static_cast<std::size_t>(b) * seq + t] = data[start + t];
            out.targets[static_cast<std::size_t>(b) * seq + t] = data[start + t + 1];
        }
    }
    return out;
}

std::vector<BpeSeqBatch> makeBpeValidationBatches(const std::vector<float>& data, int batch,
                                                  int seq) {
    const std::size_t stride = static_cast<std::size_t>(batch) * seq;
    if (stride == 0 || data.size() <= stride) {
        throw std::runtime_error("makeBpeValidationBatches: corpus too short");
    }
    std::vector<BpeSeqBatch> out;
    for (std::size_t off = 0; off + stride < data.size(); off += stride) {
        BpeSeqBatch b;
        b.tokens.resize(stride);
        b.targets.resize(stride);
        for (std::size_t i = 0; i < stride; ++i) {
            b.tokens[i] = data[off + i];
            b.targets[i] = data[off + i + 1];
        }
        out.push_back(std::move(b));
    }
    return out;
}

// Mean cross-entropy (nats) over all batch*seq rows. One pass per row with a
// max shift so exp() cannot overflow; doubles keep the reduction stable.
float bpeBatchLoss(const BpeSeqBatch& batch, const std::vector<float>& logits,
                   int num_classes) {
    const std::size_t rows = batch.tokens.size();
    if (logits.size() < rows * static_cast<std::size_t>(num_classes)) {
        throw std::runtime_error("bpeBatchLoss: logits buffer too small");
    }
    double total = 0.0;
    for (std::size_t r = 0; r < rows; ++r) {
        const float* row = logits.data() + r * static_cast<std::size_t>(num_classes);
        float maxv = row[0];
        for (int j = 1; j < num_classes; ++j) {
            maxv = std::max(maxv, row[j]);
        }
        double sum = 0.0;
        for (int j = 0; j < num_classes; ++j) {
            sum += std::exp(static_cast<double>(row[j]) - maxv);
        }
        const long long label = static_cast<long long>(batch.targets[r]);
        if (label < 0 || label >= num_classes) {
            throw std::runtime_error("bpeBatchLoss: target ID out of range");
        }
        total += -(static_cast<double>(row[label]) - maxv - std::log(sum));
    }
    return static_cast<float>(total / static_cast<double>(rows));
}