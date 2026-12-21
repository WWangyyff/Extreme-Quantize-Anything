#define ACCELERATE_NEW_LAPACK
#include "neon.cpp"
#include <Accelerate/Accelerate.h>

struct Mat {
  const void *w;
  const uint8_t *sc;
  const float *amp;
  const float *bias;
};
struct LN {
  const float *w, *b;
};
struct Layer {
  LN pre, cross, mlp;
  Mat qkv, out, cq, co, up, down;
};
static_assert(sizeof(Layer) == 30 * sizeof(void *),
              "unexpected arm64 layer layout");
static inline void norm(const LN &l, const float *x, float *y) {
  float s = 0, v = 0;
  for (int j = 0; j < N; j++)
    s += x[j];
  s *= 1.f / N;
  for (int j = 0; j < N; j++) {
    float d = x[j] - s;
    v += d * d;
  }
  float a = 1.f / sqrtf(v / N + 1e-5f);
  for (int j = 0; j < N; j++)
    y[j] = l.b[j] + l.w[j] * ((x[j] - s) * a);
}
template <int C>
static inline void linear(const Mat &mat, const float *x, float *y, int rows,
                          int group, int workers) {
  if (!group) {
    cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, C, 1, (const float *)mat.w,
                C, x, 1, 0, y, 1);
  } else if (group == -1) {
    auto w = (const float16_t *)mat.w;
    for (int r = 0; r < rows; r++) {
      float32x4_t a = {}, b = {}, d = {}, e = {};
      for (int i = 0; i < C; i += 16) {
        auto p = w + r * C + i;
        a = vfmaq_f32(a, vcvt_f32_f16(vld1_f16(p)), vld1q_f32(x + i));
        b = vfmaq_f32(b, vcvt_f32_f16(vld1_f16(p + 4)), vld1q_f32(x + i + 4));
        d = vfmaq_f32(d, vcvt_f32_f16(vld1_f16(p + 8)), vld1q_f32(x + i + 8));
        e = vfmaq_f32(e, vcvt_f32_f16(vld1_f16(p + 12)), vld1q_f32(x + i + 12));
      }
      y[r] = vaddvq_f32((a + b) + (d + e));
    }
  } else {
    auto f = group == 16 ? quant<16, true, true, C> : quant<64, true, true, C>;
    f((const uint8_t *)mat.w, mat.sc, mat.amp, x, y, rows, workers);
  }
  for (int j = 0; j < rows; j++)
    y[j] += mat.bias[j];
}
static inline void att(float *q, const float *k, const float *v, int n,
                       int stride, const float *mask, int threads) {
  parallel_rows(6, threads, [=](int first, int last) {
    alignas(64) float scores[1504];
    for (int h = first; h < last; h++) {
      float *u = q + h * 64;
      const float *keys = k + stride * h * 64;
      const float *vals = v + stride * h * 64;
      float m = -1e30f;
      for (int i = 0; i < n; i++) {
        const float *z = keys + i * 64;
        float s = 0;
#pragma clang loop vectorize(enable) interleave_count(4)
        for (int j = 0; j < 64; j++)
          s += z[j] * u[j];
        scores[i] = s * .125f + (mask ? mask[i] : 0.f);
        m = std::max(m, scores[i]);
      }
      for (int i = 0; i < n; i++)
        scores[i] -= m;
      vvexpf(scores, scores, &n);
      float sum = 0;
      float32x4_t acc[16] = {};
      for (int i = 0; i < n; i++) {
        sum += scores[i];
#pragma clang loop unroll(full)
        for (int j = 0; j < 16; j++)
          acc[j] =
              vfmaq_n_f32(acc[j], vld1q_f32(vals + i * 64 + 4 * j), scores[i]);
      }
      for (int j = 0; j < 16; j++)
        vst1q_f32(u + 4 * j, acc[j] * (1.f / sum));
    }
  });
}
extern "C" void blockstep(const Layer *layers, const LN *final,
                          const float *cross, const float *bias, int n,
                          float *cache, const float *in, const float *pos,
                          int start, int len, int group, int workers,
                          int threads, float *output) {
  alignas(64) float x[N], z[3 * N], t[N], wide[4 * N], tmp[4 * N];
  constexpr int S = 232;
  for (int p = start; p < start + len; p++) {
    for (int j = 0; j < N; j++)
      x[j] = in[(p - start) * N + j] + pos[p * N + j];
    for (int i = 0; i < 4; i++) {
      auto &b = layers[i];
      norm(b.pre, x, t);
      linear<N>(b.qkv, t, z, 3 * N, group, workers);
      auto k = cache + i * 2 * N * S, v = k + N * S;
      for (int h = 0; h < 6; h++) {
        memcpy(k + (h * S + p) * 64, z + N + h * 64, 256);
        memcpy(v + (h * S + p) * 64, z + 2 * N + h * 64, 256);
      }
      att(z, k, v, p + 1, S, nullptr, 1);
      linear<N>(b.out, z, t, N, group, workers);
      for (int j = 0; j < N; j++)
        x[j] += t[j];
      norm(b.cross, x, t);
      linear<N>(b.cq, t, z, N, group, workers);
      auto ck = cross + i * 2 * N * n;
      att(z, ck, ck + N * n, n, n, bias, threads);
      linear<N>(b.co, z, t, N, group, workers);
      for (int j = 0; j < N; j++)
        x[j] += t[j];
      norm(b.mlp, x, t);
      linear<N>(b.up, t, wide, 4 * N, group, workers);
      constexpr int M = 4 * N;
      // Approximate the Gaussian CDF with the five-term erf approximation.
      for (int j = 0; j < M; j++)
        tmp[j] = -.5f * wide[j] * wide[j];
      vvexpf(tmp, tmp, &M);
      for (int j = 0; j < M; j++) {
        float f = 1.f / (1.f + .23164189f * std::abs(wide[j]));
        float c =
            .5f * tmp[j] * f *
            (.254829592f +
             f * (-.284496736f +
                  f * (1.421413741f + f * (-1.453152027f + f * 1.061405429f))));
        wide[j] *= wide[j] < 0 ? c : (1.f - c);
      }
      linear<4 * N>(b.down, wide, t, N, group, workers);
      for (int j = 0; j < N; j++)
        x[j] += t[j];
    }
  }
  norm(*final, x, output);
}
