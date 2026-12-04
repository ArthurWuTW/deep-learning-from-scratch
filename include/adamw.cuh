#pragma once

// AdamW (decoupled weight decay), matching torch.optim.AdamW exactly:
//   m     = beta1 * m + (1 - beta1) * g
//   v     = beta2 * v + (1 - beta2) * g^2
//   p     = p * (1 - weight_decay * lr)
//   bc1   = 1 - beta1^step
//   bc2   = 1 - beta2^step
//   p     = p - (lr / bc1) * m / (sqrt(v) / sqrt(bc2) + eps)
//
// p, m, v are updated in place (m, v are the persistent optimizer state,
// initialized to zero). One element per thread.

void adamw_step(float* p, const float* g, float* m, float* v, int n, float lr, float beta1,
                float beta2, float eps, float weight_decay, long long step);
