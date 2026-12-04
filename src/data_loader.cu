#include "data_loader.cuh"

#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace {

std::vector<uint8_t> readBytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open file: " + path);
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

}  // namespace

std::vector<float> loadTokenFile(const std::string& path) {
    const std::vector<uint8_t> bytes = readBytes(path);
    std::vector<float> out(bytes.size());
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        out[i] = static_cast<float>(bytes[i]);
    }
    return out;
}

std::vector<std::string> loadVocab(const std::string& path) {
    const std::vector<uint8_t> bytes = readBytes(path);
    // The file is a sequence of (character, '\n') pairs. Reading it this way keeps
    // the newline character (a valid vocabulary entry) intact, which a line-based
    // reader would turn into an empty string.
    if (bytes.size() % 2 != 0) {
        throw std::runtime_error("vocab file has unexpected size: " + path);
    }
    std::vector<std::string> vocab;
    vocab.reserve(bytes.size() / 2);
    for (std::size_t i = 0; i < bytes.size(); i += 2) {
        if (bytes[i + 1] != static_cast<uint8_t>('\n')) {
            throw std::runtime_error("vocab file is not char-per-line: " + path);
        }
        vocab.emplace_back(1, static_cast<char>(bytes[i]));
    }
    return vocab;
}

SeqBatch sampleRandomBatch(const std::vector<float>& data, int batch, int seq, std::mt19937& rng) {
    if (batch <= 0 || seq <= 0) {
        throw std::invalid_argument("sampleRandomBatch: batch and seq must be positive");
    }
    if (data.size() <= static_cast<std::size_t>(seq)) {
        throw std::invalid_argument("sampleRandomBatch: data shorter than seq");
    }
    // The last usable start index leaves room for one target token past the window.
    const std::size_t max_start = data.size() - static_cast<std::size_t>(seq) - 1;
    std::uniform_int_distribution<std::size_t> dist(0, max_start);

    SeqBatch out;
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

std::vector<SeqBatch> makeValidationBatches(const std::vector<float>& data, int batch, int seq) {
    if (batch <= 0 || seq <= 0) {
        throw std::invalid_argument("makeValidationBatches: batch and seq must be positive");
    }
    const std::size_t chunk = static_cast<std::size_t>(batch) * seq;
    // Each batch consumes `chunk` input tokens plus one target token per row, so a
    // full batch needs chunk + 1 tokens of headroom.
    if (data.size() < chunk + 1) {
        throw std::invalid_argument("makeValidationBatches: data too short for one batch");
    }
    const std::size_t num_batches = (data.size() - 1) / chunk;

    std::vector<SeqBatch> out;
    out.reserve(num_batches);
    for (std::size_t i = 0; i < num_batches; ++i) {
        const std::size_t base = i * chunk;
        SeqBatch b;
        b.tokens.resize(chunk);
        b.targets.resize(chunk);
        for (std::size_t j = 0; j < chunk; ++j) {
            b.tokens[j] = data[base + j];
            b.targets[j] = data[base + j + 1];
        }
        out.push_back(std::move(b));
    }
    return out;
}