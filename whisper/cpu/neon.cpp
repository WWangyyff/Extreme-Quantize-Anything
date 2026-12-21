// Whisper Tiny CPU kernels for arm64 macOS. No GPU runtime.
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <dispatch/dispatch.h>
constexpr int N = 384;
template <class F> inline void parallel_rows(int rows, int workers, F work) {
  if (workers <= 1) {
    work(0, rows);
    return;
  }
  dispatch_apply(workers,
                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(size_t k) {
                   work(rows * k / workers, rows * (k + 1) / workers);
                 });
}

extern "C" void dense(const void *W, const float *x, float *out, int rows,
                      int workers, int mode) {
  parallel_rows(rows, workers, [=](int start, int end) {
    for (int r = start; r < end; r++) {
      float32x4_t a = {}, b = {}, c = {}, d = {};
      for (int i = 0; i < N; i += 16) {
        const int j = r * N + i;
        auto w = [&](int l) {
          return mode ? vcvt_f32_f16(vld1_f16(((const float16_t *)W) + j + l))
                      : vld1q_f32(((const float *)W) + j + l);
        };
        a = vfmaq_f32(a, w(0), vld1q_f32(x + i));
        b = vfmaq_f32(b, w(4), vld1q_f32(x + i + 4));
        c = vfmaq_f32(c, w(8), vld1q_f32(x + i + 8));
        d = vfmaq_f32(d, w(12), vld1q_f32(x + i + 12));
      }
      out[r] = vaddvq_f32((a + b) + (c + d));
    }
  });
}

template <int G, bool THREE, bool HI, int WIDTH = 384>
static void quant(const uint8_t *w, const uint8_t *scales, const float *amp,
                  const float *x, float *out, int rows, int workers) {
  constexpr int N = WIDTH;
  constexpr int ng = N / G;
  alignas(64) int8_t high[N], low[N];
  alignas(64) float factor[ng];
  for (int g = 0; g < ng; g++) {
    float peak = 1e-20f;
    for (int i = g * G; i < g * G + G; i++)
      peak = std::max(peak, std::abs(x[i]));
    float m = 127.f / peak;
    factor[g] = 1.f / (m * (HI ? 128 : 1));
    for (int i = g * G; i < g * G + G; i++) {
      high[i] = lrintf(x[i] * m);
      low[i] = lrintf((x[i] * m - high[i]) * 128.f);
    }
  }
  float corr[ng] = {};
  if constexpr (THREE)
    for (int g = 0; g < ng; g++) {
      for (int i = 0; i < G; i++)
        corr[g] +=
            HI ? 128 * high[g * G + i] + low[g * G + i] : high[g * G + i];
      corr[g] *= factor[g];
    }
  parallel_rows(
      rows, workers, [=, &corr, &factor, &high, &low](int start, int end) {
        for (int r = start; r < end; r++) {
          float32x4_t acc = {};
          for (int off = 0; off < N; off += 128) {
            const uint8_t *p = w + (r * N + off) * (THREE ? 3 : 4) / 8;
            int8x16_t v[8];
            if constexpr (THREE) {
              uint8x16_t a = vld1q_u8(p), b = vld1q_u8(p + 16),
                         c = vld1q_u8(p + 32);
              // Four 3-bit codes in each 12-bit unit, a separate zero per
              // group.
              v[0] = vreinterpretq_s8_u8(a & 7);
              v[1] = vreinterpretq_s8_u8((a >> 3) & 7);
              v[2] = vreinterpretq_s8_u8(b & 7);
              v[3] = vreinterpretq_s8_u8((b >> 3) & 7);
              v[4] = vreinterpretq_s8_u8(c & 7);
              v[5] = vreinterpretq_s8_u8((c >> 3) & 7);
              v[6] = vreinterpretq_s8_u8((a >> 6) | ((c >> 4) & 4));
              v[7] = vreinterpretq_s8_u8((b >> 6) | ((c >> 5) & 4));
            } else {
#pragma clang loop unroll(full)
              for (int j = 0; j < 4; j++) {
                int8x16_t a = vreinterpretq_s8_u8(vld1q_u8(p + 16 * j));
                v[j * 2] = (a << 4) >> 4;
                v[j * 2 + 1] = a >> 4;
              }
            }
            int32x4_t dots[128 / G];
#pragma clang loop unroll(full)
            for (int g = 0; g < 128 / G; g++) {
              int32x4_t hi = {}, lo = {};
#pragma clang loop unroll(full)
              for (int l = 0; l < G / 16; l++) {
                int j = g * (G / 16) + l;
                hi = vdotq_s32(hi, v[j], vld1q_s8(high + off + 16 * j));
                if constexpr (HI)
                  lo = vdotq_s32(lo, v[j], vld1q_s8(low + off + 16 * j));
              }
              dots[g] = HI ? ((hi << 7) + lo) : hi;
            }
            // scale, and for raw 3-bit codes the zero point, interleaved by
            // row.
            auto ss = scales + r * ng * (THREE ? 2 : 1) + off / G;
            if constexpr (G == 16) {
#pragma clang loop unroll(full)
              for (int j = 0; j < 8; j += 4) {
                auto dp = vpaddq_s32(vpaddq_s32(dots[j], dots[j + 1]),
                                     vpaddq_s32(dots[j + 2], dots[j + 3]));
                auto sc = vmovl_u8(vld1_u8(ss));
                auto expanded = j == 0 ? vmovl_u16(vget_low_u16(sc))
                                       : vmovl_u16(vget_high_u16(sc));
                auto f =
                    vcvtq_f32_u32(expanded) * vld1q_f32(factor + off / G + j);
                acc = vfmaq_f32(acc, f, vcvtq_f32_s32(dp));
              }
            } else {
              acc = vfmaq_n_f32(acc, vcvtq_f32_s32(dots[0]),
                                factor[off / G] * ss[0]);
              acc = vfmaq_n_f32(acc, vcvtq_f32_s32(dots[1]),
                                factor[off / G + 1] * ss[1]);
            }
          }
          float y = vaddvq_f32(acc);
          if constexpr (THREE) {
            auto z = scales + r * ng * 2 + ng;
            for (int g = 0; g < ng; g++) {
              y -= corr[g] * (z[g] * z[g - ng]);
            }
          }
          out[r] = y * amp[r];
        }
      });
}
extern "C" void project(const uint8_t *w, const uint8_t *s, const float *a,
                        const float *x, float *out, int rows, int workers,
                        int group, int bits, int hi) {
#define CALL(G, B)                                                             \
  (hi ? quant<G, B, true> : quant<G, B, false>)(w, s, a, x, out, rows, workers)
  if (group == 16) {
    if (bits == 3)
      CALL(16, true);
    else
      CALL(16, false);
  } else {
    if (bits == 3)
      CALL(64, true);
    else
      CALL(64, false);
  }
}

// Unpack a requested row of the tied input embedding, including the column
// mean.
extern "C" void embed3(const uint8_t *w, const uint8_t *scales,
                       const float *amp, const float *mean, const int32_t *ids,
                       float *dst, int count, int group) {
  int ng = N / group;
  for (int l = 0; l < count; l++) {
    int r = ids[l];
    auto sc = scales + r * 2 * ng;
    auto z = sc + ng;
    for (int i = 0; i < N; i++) {
      auto p = w + r * 144 + (i / 128) * 48 + i % 16;
      int b = (i / 16) % 8;
      int v = b < 6 ? (p[(b / 2) * 16] >> ((b % 2) * 3)) & 7
                    : (p[(b - 6) * 16] >> 6) | ((p[32] >> (b - 2)) & 4);
      dst[l * N + i] = mean[i] + (v - z[i / group]) * (amp[r] * sc[i / group]);
    }
  }
}
