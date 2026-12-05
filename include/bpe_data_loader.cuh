#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

// Data loading for the BPE (TinyStories) pipeline.
//
// Produced by scripts/prepare_tinystories.py:
//   data/train.bin  uint16 token IDs, gpt2 BPE vocabulary (50257 entries)
//   data/val.bin    uint16 token IDs
//   data/vocab_decode.bin
//       uint32 vocab_size, then vocab_size entries of
//       (uint16 byte_len, byte_len UTF-8 bytes)
//
// This is deliberately separate from data_loader.cuh, which reads the
// character-level uint8 streams used by the TinyShakespeare model. The two
// share file names under data/ but not formats.

// A next-token-prediction batch. For row b and position t:
//   tokens[b, t]  = the input token ID
//   targets[b, t] = the following token ID (tokens[b, t + 1])
// Both are laid out row-major with batch * seq elements. Token IDs are held as
// FP32 because the model consumes IDs as FP32; 50257 is exactly representable.
struct BpeSeqBatch {
    std::vector<float> tokens;
    std::vector<float> targets;
};

// Loads a uint16 token file into FP32 token IDs.
std::vector<float> loadBpeTokenFile(const std::string& path);

// Loads vocab_decode.bin into a vector of decoded token strings, indexed by ID.
// The table is fully consumed; a trailing-byte mismatch is an error.
std::vector<std::string> loadVocabDecode(const std::string& path);

// Concatenates the decoded text of `ids`. Unknown IDs (> vocab size) are
// replaced with a placeholder rather than throwing, so generation loops can
// print partial output.
std::string decodeTokenIds(const std::vector<std::string>& vocab,
                           const std::vector<float>& ids);

// Samples one random batch with a uniformly random start offset.
// Requires data.size() > seq.
BpeSeqBatch sampleBpeBatch(const std::vector<float>& data, int batch, int seq,
                           std::mt19937& rng);

// Builds deterministic, non-overlapping validation batches that tile `data`
// from the start. A trailing partial batch is dropped.
std::vector<BpeSeqBatch> makeBpeValidationBatches(const std::vector<float>& data, int batch,
                                                  int seq);

// Mean cross-entropy loss (nats) over a batch, given per-position logits.
// `logits` is (batch * seq, num_classes) row-major.
float bpeBatchLoss(const BpeSeqBatch& batch, const std::vector<float>& logits,
                   int num_classes);