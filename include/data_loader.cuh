#pragma once

#include <random>
#include <string>
#include <vector>

// Data loading for character-level TinyShakespeare training / generation.
//
// Token files (data/train.bin, data/val.bin) are raw uint8 streams: one byte per
// token, token IDs in [0, vocab). They are loaded into FP32 vectors because the
// Transformer consumes token IDs as FP32 (small integers, exact in FP32).

// A next-token-prediction batch. For row b and position t:
//   tokens[b, t]  = the input character
//   targets[b, t] = the character that follows it (tokens[b, t + 1])
// Both are laid out row-major with `batch * seq` elements.
struct SeqBatch {
    std::vector<float> tokens;
    std::vector<float> targets;
};

// Loads a raw uint8 token file into a float vector (token IDs as FP32).
std::vector<float> loadTokenFile(const std::string& path);

// Loads vocab.txt into a vector of single-character strings, indexed by token ID.
// The file stores one character per line; because the vocabulary contains the
// newline character itself, it is parsed as raw (char, '\n') byte pairs.
std::vector<std::string> loadVocab(const std::string& path);

// Samples one random batch from `data` with a uniformly random starting offset.
// Requires data.size() > seq.
SeqBatch sampleRandomBatch(const std::vector<float>& data, int batch, int seq, std::mt19937& rng);

// Builds deterministic, non-overlapping validation batches that tile `data` from
// the start. A trailing partial batch is dropped, so every returned batch has
// exactly `batch * seq` tokens.
std::vector<SeqBatch> makeValidationBatches(const std::vector<float>& data, int batch, int seq);