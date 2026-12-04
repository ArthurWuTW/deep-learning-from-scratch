#pragma once

// Multi-head attention head split / merge (pure layout transforms, no math).
//
// split: in (batch, seq, heads * head_dim) -> out (batch * heads, seq, head_dim)
//        out[b * heads + h, t, d] = in[b, t, h * head_dim + d]
// merge: inverse of split.

void head_split(const float* in, float* out, int batch, int seq, int heads, int head_dim);
void head_merge(const float* in, float* out, int batch, int seq, int heads, int head_dim);
