#pragma once

// Embedding lookup + learned positional embedding.
//
// Forward:  out[b, t, c] = emb[tok[b, t], c] + pos[t, c]
//   emb: (vocab, channels), pos: (seq, channels), tok: (batch * seq) token IDs
//   stored as FP32 (small integers, exact in FP32), out: (batch, seq, channels)
//
// Backward (from d_out):
//   d_emb[v, c] = sum over (b, t) with tok[b, t] == v of d_out[b, t, c]
//   d_pos[t, c] = sum over b of d_out[b, t, c]
// Both reductions are deterministic (no atomics).

void embedding_forward(const float* emb, const float* pos, const float* tok, float* out,
                       int batch, int seq, int vocab, int channels);

void embedding_backward(const float* tok, const float* d_out, float* d_emb, float* d_pos,
                        int batch, int seq, int vocab, int channels);
