// Single-controller AArch64. All shapes are fixed and checked by arm_actor.py.
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>

namespace {
struct Layer {
  const void *w;
  const float *s, *b;
};
struct Net {
  const float *hm, *hi, *gm, *gi;
  Layer l[18];
  const float *extra[10];
};
static_assert(sizeof(Net) == 68 * sizeof(void *));
enum Mode { Dense, Group, Row, Packed, Residual };
constexpr int D = 192;

inline float dot(const float *a, const float *b, int n) {
  float32x4_t u = {}, v = {}, r = {}, s = {};
  for (int j = 0; j < n; j += 16) {
    u = vfmaq_f32(u, vld1q_f32(a + j), vld1q_f32(b + j));
    v = vfmaq_f32(v, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
    r = vfmaq_f32(r, vld1q_f32(a + j + 8), vld1q_f32(b + j + 8));
    s = vfmaq_f32(s, vld1q_f32(a + j + 12), vld1q_f32(b + j + 12));
  }
  return vaddvq_f32((u + r) + (v + s));
}
inline void head(const Layer &l, const float *x, float *y, int k) {
  for (int j = 0; j < 29; j++)
    y[j] = l.b[j] + dot(x, static_cast<const float *>(l.w) + j * k, k);
}
// Process 16 output channels together. Ten tokens are two tiles of five.
template <int M>
void dense(const Layer &l, const float *x, float *y, int k, int n) {
  for (int j = 0; j < n; j += 16) {
    auto w = static_cast<const float *>(l.w) + j * k;
    float32x4_t v[M][4];
    for (int i = 0; i < M; i++)
      for (int r = 0; r < 4; r++)
        v[i][r] = vld1q_f32(l.b + j + 4 * r);
    for (int p = 0; p < k; p++) {
      const auto a = vld1q_f32_x4(w + p * 16);
      for (int i = 0; i < M; i++)
        for (int r = 0; r < 4; r++)
          v[i][r] = vfmaq_n_f32(v[i][r], a.val[r], x[i * k + p]);
    }
    for (int i = 0; i < M; i++)
      for (int r = 0; r < 4; r++)
        vst1q_f32(y + i * n + j + 4 * r, v[i][r]);
  }
}
inline float maxabs(const float *x, int n) {
  auto a = vdupq_n_f32(1e-20f), b = a, c = a, d = a;
  for (int j = 0; j < n; j += 16) {
    a = vmaxq_f32(a, vabsq_f32(vld1q_f32(x + j)));
    b = vmaxq_f32(b, vabsq_f32(vld1q_f32(x + j + 4)));
    c = vmaxq_f32(c, vabsq_f32(vld1q_f32(x + j + 8)));
    d = vmaxq_f32(d, vabsq_f32(vld1q_f32(x + j + 12)));
  }
  return vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
}
template <bool Fine>
inline void quant(const float *x, int8_t *q, int8_t *lo, float *scale, int n) {
  float f = maxabs(x, n);
  float inv = (Fine ? 16129.f : 127.f) / f;
  *scale = f / (Fine ? 16129.f : 127.f);
  for (int j = 0; j < n; j += 8) {
    auto a = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j), inv));
    auto b = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 4), inv));
    auto v = vcombine_s16(vmovn_s32(a), vmovn_s32(b));
    if constexpr (Fine) {
      auto h = vrshrq_n_s16(v, 7);
      vst1_s8(lo + j, vmovn_s16(v - vshlq_n_s16(h, 7)));
      v = h;
    }
    vst1_s8(q + j, vmovn_s16(v));
  }
}
// Layout [out/16, K/4, 4, 16]. A lane contains four consecutive inputs.
// Packed variant reads 3 bytes per eight codes in planes, without a dense copy.
template <int M, Mode mode>
void integer(const Layer &l, const float *x, float *y, int k, int n) {
  constexpr bool row = mode == Row, fine = mode == Residual,
                 pack = mode == Packed;
  constexpr int width = M == 1 ? 3840 : 512;
  int K = (k + 63) & ~63, step = row ? K : 64, groups = K / step;
  alignas(64) int8_t q[M][width], lo[M][width];
  float scales[M][width / 64];
  for (int i = 0; i < M; i++) {
    alignas(64) float buf[width];
    const float *u = x + i * k;
    if (K != k) {
      std::copy_n(u, k, buf);
      std::fill(buf + k, buf + K, 0.f);
      u = buf;
    }
    for (int g = 0; g < groups; g++)
      quant<fine>(u + g * step, q[i] + g * step, lo[i] + g * step,
                  &scales[i][g], step);
  }
  for (int j = 0; j < n; j += 16) {
    float32x4_t acc[M][4];
    for (int i = 0; i < M; i++)
      for (int r = 0; r < 4; r++)
        acc[i][r] = vld1q_f32(l.b + j + 4 * r);
    for (int g = 0; g < groups; g++) {
      int32x4_t v[M][4] = {}, vl[M][4] = {};
      auto base = static_cast<const int8_t *>(l.w) +
                  (j * K + g * step * 16) * (pack ? 3 : 8) / 8;
      if constexpr (fine && M == 5) {
        // 5 tokens x 8 outputs per pass leaves room for both activation parts.
        for (int half = 0; half < 4; half += 2) {
          int32x4_t high[5][2] = {}, low[5][2] = {};
          for (int p = 0; p < 64; p += 16) {
#define PART(L)                                                                \
  {                                                                            \
    auto w0 = vld1q_s8(base + p * 16 + 64 * L + 16 * half);                    \
    auto w1 = vld1q_s8(base + p * 16 + 64 * L + 16 * half + 16);               \
    for (int i = 0; i < 5; i++) {                                              \
      auto a = vld1q_s8(q[i] + 64 * g + p), b = vld1q_s8(lo[i] + 64 * g + p);  \
      high[i][0] = vdotq_laneq_s32(high[i][0], w0, a, L);                      \
      high[i][1] = vdotq_laneq_s32(high[i][1], w1, a, L);                      \
      low[i][0] = vdotq_laneq_s32(low[i][0], w0, b, L);                        \
      low[i][1] = vdotq_laneq_s32(low[i][1], w1, b, L);                        \
    }                                                                          \
  }
            PART(0) PART(1) PART(2) PART(3)
#undef PART
          }
          for (int i = 0; i < 5; i++)
            for (int r = 0; r < 2; r++)
              v[i][half + r] = low[i][r] + vshlq_n_s32(high[i][r], 7);
        }
      } else {
        for (int p = 0; p < step; p += 16) {
          int8x16_t u[M], low[M];
          for (int i = 0; i < M; i++) {
            u[i] = vld1q_s8(q[i] + g * step + p);
            if constexpr (fine)
              low[i] = vld1q_s8(lo[i] + g * step + p);
          }
          int8x16_t ww[16];
          if constexpr (pack) {
            for (int t = 0; t < 2; t++) {
              auto src =
                  reinterpret_cast<const uint8_t *>(base + p * 6 + t * 48);
              auto a = vld1q_u8(src), b = vld1q_u8(src + 16),
                   c = vld1q_u8(src + 32);
              auto mask = vdupq_n_u8(7);
              auto off = vdupq_n_s8(4);
              auto dest = ww + t * 8;
              dest[0] = vreinterpretq_s8_u8(a & mask) - off;
              dest[1] = vreinterpretq_s8_u8((a >> 3) & mask) - off;
              dest[2] = vreinterpretq_s8_u8(b & mask) - off;
              dest[3] = vreinterpretq_s8_u8((b >> 3) & mask) - off;
              dest[4] = vreinterpretq_s8_u8(c & mask) - off;
              dest[5] = vreinterpretq_s8_u8((c >> 3) & mask) - off;
              dest[6] = vreinterpretq_s8_u8((a >> 6) | ((c >> 4) & 4)) - off;
              dest[7] = vreinterpretq_s8_u8((b >> 6) | ((c >> 5) & 4)) - off;
            }
          } else {
            for (int t = 0; t < 16; t++)
              ww[t] = vld1q_s8(base + p * 16 + t * 16);
          }
#define STEP(L)                                                                \
  for (int r = 0; r < 4; r++)                                                  \
    for (int i = 0; i < M; i++) {                                              \
      v[i][r] = vdotq_laneq_s32(v[i][r], ww[L * 4 + r], u[i], L);              \
      if constexpr (fine)                                                      \
        vl[i][r] = vdotq_laneq_s32(vl[i][r], ww[L * 4 + r], low[i], L);        \
    }
          STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
        }
      }
      auto ws = l.s + (j * groups + g * 16) * (pack ? 2 : 1);
      for (int i = 0; i < M; i++) {
        float sum = 0;
        if constexpr (pack) {
          int16x8_t a = {};
          for (int p = 0; p < step; p += 16)
            a = vpadalq_s8(a, vld1q_s8(q[i] + g * step + p));
          sum = vaddvq_s16(a);
        }
        for (int r = 0; r < 4; r++) {
          auto z = v[i][r];
          if constexpr (fine && M != 5)
            z = vl[i][r] + vshlq_n_s32(z, 7);
          auto f = vcvtq_f32_s32(z);
          if constexpr (pack)
            f = vfmaq_n_f32(f, vld1q_f32(ws + 16 + 4 * r), sum);
          acc[i][r] = vfmaq_f32(
              acc[i][r], f, vmulq_n_f32(vld1q_f32(ws + 4 * r), scales[i][g]));
        }
      }
    }
    for (int i = 0; i < M; i++)
      for (int r = 0; r < 4; r++)
        vst1q_f32(y + i * n + j + 4 * r, acc[i][r]);
  }
}
template <int M>
void linear(const Layer &l, const float *x, float *y, int k, int n,
            int engine) {
  switch (engine) {
  case Dense:
    dense<M>(l, x, y, k, n);
    break;
  case Group:
    integer<M, Group>(l, x, y, k, n);
    break;
  case Packed:
    integer<M, Packed>(l, x, y, k, n);
    break;
  case Residual:
    integer<M, Residual>(l, x, y, k, n);
    break;
  case Row:
    integer<M, Row>(l, x, y, k, n);
    break;
  }
}
void ten(const Layer &l, const float *x, float *y, int k, int n, int engine) {
  linear<5>(l, x, y, k, n, engine);
  linear<5>(l, x + 5 * k, y + 5 * n, k, n, engine);
}
void vibed(const Net &a, const float *history, const float *goal, float *action,
           int engine) {
  alignas(64) float buf[2][2048];
  constexpr int dim[] = {730, 2048, 1024, 512, 256, 1022, 2048, 1024, 512, 256};
  for (int i = 0; i < 730; i++)
    buf[0][i] = (goal[i] - a.gm[i]) * a.gi[i];
  for (int i = 0; i < 9; i++) {
    float *y = buf[1 - i % 2];
    linear<1>(a.l[i], buf[i % 2], y, dim[i], i == 4 ? 32 : dim[i + 1], engine);
    if (i == 4) {
      for (int j = 0; j < 32; j++)
        y[j] = tanhf(y[j]);
      for (int j = 0; j < 990; j++)
        y[32 + j] = (history[j] - a.hm[j % 99]) * a.hi[j % 99];
    } else
      for (int j = 0; j < dim[i + 1]; j++)
        if (y[j] < 0)
          y[j] = expm1f(y[j]);
  }
  head(a.l[9], buf[1], action, 256);
}
void norm(const float *x, float *z, const float *w, const float *b) {
  for (int i = 0; i < 10; i++, x += D, z += D) {
    float32x4_t s = {}, v = {};
    for (int j = 0; j < D; j += 4)
      s += vld1q_f32(x + j);
    float m = vaddvq_f32(s) / D;
    for (int j = 0; j < D; j += 4) {
      auto t = vld1q_f32(x + j) - vdupq_n_f32(m);
      v = vfmaq_f32(v, t, t);
    }
    float inv = 1.f / sqrtf(vaddvq_f32(v) / D + 1.e-5f);
    for (int j = 0; j < D; j++)
      z[j] = (x[j] - m) * inv * w[j] + b[j];
  }
}
void attention(const float *q, const float *k, const float *v, float *y) {
  for (int i = 0; i < 20; i++)
    for (int h = 0; h < D; h += 48) {
      float scores[20], ma = -INFINITY, sum = 0;
      for (int j = 0; j < 20; j++) {
        scores[j] =
            dot(q + i * D + h, k + j * D + h, 48) * 0.14433756729740645f;
        ma = std::max(ma, scores[j]);
      }
      for (float &z : scores) {
        z = expf(z - ma);
        sum += z;
      }
      for (int p = 0; p < 48; p += 4) {
        float32x4_t z = {};
        for (int j = 0; j < 20; j++)
          z = vfmaq_n_f32(z, vld1q_f32(v + j * D + h + p), scores[j]);
        vst1q_f32(y + i * D + h + p, vmulq_n_f32(z, 1.f / sum));
      }
    }
}
inline float silu(float x) { return x / (1.f + expf(-x)); }
void transformer(const Net &a, const float *history, const float *goal,
                 float *action, int engine) {
  constexpr int L = D * 10;
  alignas(64) float x[2 * L], z[L], q[2 * L], k[2 * L], v[2 * L], y[2 * L],
      gate[5120], value[5120], read[2 * L];
  auto f = a.extra;
  for (int i = 0; i < 730; i++)
    z[i] = (goal[i] - a.gm[i]) * a.gi[i];
  ten(a.l[0], z, x, 73, D, engine);
  for (int i = 0; i < 990; i++)
    z[i] = (history[i] - a.hm[i % 99]) * a.hi[i % 99];
  ten(a.l[1], z, x + L, 99, D, engine);
  for (int b = 0; b < 2; b++) {
    norm(x + L * b, z, f[b * 2], f[b * 2 + 1]);
    ten(a.l[6 + b], z, v + b * L, D, D, engine);
    for (int j = 0; j < L; j++)
      z[j] += f[8 + b][j];
    ten(a.l[2 + b], z, q + b * L, D, D, engine);
    ten(a.l[4 + b], z, k + b * L, D, D, engine);
  }
  attention(q, k, v, y);
  for (int b = 0; b < 2; b++) {
    auto src = x + b * L;
    ten(a.l[8 + b], y + b * L, z, D, D, engine);
    for (int j = 0; j < L; j++)
      src[j] += z[j];
    norm(src, z, f[6 - 2 * b], f[7 - 2 * b]);
    auto layers = a.l + 13 - 3 * b;
    ten(layers[0], z, gate, D, 512, engine);
    ten(layers[1], z, value, D, 512, engine);
    for (int j = 0; j < 5120; j++)
      gate[j] = silu(gate[j]) * value[j];
    ten(layers[2], gate, z, 512, D, engine);
    // Readout order H then R, unlike the joint attention input.
    for (int j = 0; j < L; j++)
      read[(1 - b) * L + j] = src[j] + z[j];
  }
  linear<1>(a.l[16], read, z, 2 * L, D, engine);
  for (int i = 0; i < D; i++)
    z[i] = silu(z[i]);
  head(a.l[17], z, action, D);
}
} // namespace
extern "C" void forward_cpu(const Net *a, const float *h, const float *g,
                            float *out, int tf, int mode, int count) {
  for (int i = 0; i < count; i++)
    (tf ? transformer : vibed)(*a, h + i * 990, g + i * 730, out + i * 29,
                               mode);
}
