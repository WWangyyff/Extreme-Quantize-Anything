#include <algorithm>
#include <arm_neon.h>
#include <arm_sme.h>
#include <cassert>
#include <cmath>
#include <dispatch/dispatch.h>
#include <stdint.h>
// Each 32-by-32 tile uses four 16-by-16 FP32 accumulators.
// Left and right panels both store K groups of 32 contiguous rows.
// This library targets M5 (512-bit streaming vector length).
#include <cstring>
extern "C" int lanes() { return svcntsw(); }
__arm_new("za") __arm_locally_streaming static void gmm(const float *A,
                                                        const float *B,
                                                        float *C, int m, int n,
                                                        int K, int ld) {
  auto pg = svptrue_b32();
  for (int i = 0; i < m; i += 32) {
    auto a = A + i * K;
    for (int j = 0; j < n; j += 32) {
      auto b = B + j * K;
      svzero_za();
#pragma clang loop unroll_count(4)
      for (int k = 0; k < K; k++) {
        auto x = svld1_f32(pg, a + k * 32);
        auto y = svld1_f32(pg, b + k * 32);
        auto z = svld1_f32(pg, a + k * 32 + 16);
        auto w = svld1_f32(pg, b + k * 32 + 16);
        svmopa_za32_f32_m(0, pg, pg, x, y);
        svmopa_za32_f32_m(1, pg, pg, x, w);
        svmopa_za32_f32_m(2, pg, pg, z, y);
        svmopa_za32_f32_m(3, pg, pg, z, w);
      }
#pragma clang loop unroll(full)
      for (int r = 0; r < 16; r++) {
        auto c = C + (i + r) * ld + j;
        svst1_hor_za32(0, r, pg, c);
        svst1_hor_za32(1, r, pg, c + 16);
        svst1_hor_za32(2, r, pg, c + 16 * ld);
        svst1_hor_za32(3, r, pg, c + 16 * ld + 16);
      }
    }
  }
}
template <class F> static inline void parallel(int tasks, int nw, F fn) {
  if (nw == 1) {
    fn(0, tasks);
    return;
  }
  dispatch_apply(nw, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(size_t i) {
                   fn(tasks * i / nw, tasks * (i + 1) / nw);
                 });
}
static void product(const void *A, const void *B, float *C, int m, int n, int k,
                    int threads) {
  parallel(m / 32, threads, [=](int p, int e) {
    gmm((const float *)A + p * 32 * k, (const float *)B, C + p * 32 * n,
        (e - p) * 32, n, k, n);
  });
}
static inline void transpose4(float *dst, int stride, float32x4_t a,
                              float32x4_t b, float32x4_t c, float32x4_t d) {
  auto t0 = vzip1q_f32(a, b), t1 = vzip2q_f32(a, b), t2 = vzip1q_f32(c, d),
       t3 = vzip2q_f32(c, d);
  vst1q_f32(dst, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
  vst1q_f32(dst + stride, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
  vst1q_f32(dst + 2 * stride, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
  vst1q_f32(dst + 3 * stride,
            vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
}

static inline float32x4_t expo(float32x4_t x) {
  // x <= 0, range reduction to [-log(2)/2, log(2)/2].
  auto y = vmaxq_f32(x, vdupq_n_f32(-86.f));
  auto f = vrndnq_f32(y * 1.44269504089f);
  auto t = vfmsq_n_f32(y, f, 0.693145751953125f);
  t = vfmsq_n_f32(t, f, 1.42860676533e-6f);
  float32x4_t poly = vdupq_n_f32(0.001388889f);
  poly = vfmaq_f32(vdupq_n_f32(.008333333f), t, poly);
  poly = vfmaq_f32(vdupq_n_f32(.041666667f), t, poly);
  poly = vfmaq_f32(vdupq_n_f32(.166666667f), t, poly);
  poly = vfmaq_f32(vdupq_n_f32(.5f), t, poly);
  poly = vfmaq_f32(vdupq_n_f32(1.f), t, poly);
  poly = vfmaq_f32(vdupq_n_f32(1.f), t, poly);
  return vreinterpretq_f32_s32(vreinterpretq_s32_f32(poly) +
                               (vcvtq_s32_f32(f) << 23));
}
static inline void softpack(float *__restrict src, float *__restrict dst,
                            int width) {
  for (int j = 0; j < 32; j += 4) {
    float32x4_t ma = vdupq_n_f32(-1e30f), mb = ma, mc = ma, md = ma;
    auto z = src + j * width;
    for (int i = 0; i < width; i += 4) {
      ma = vmaxq_f32(ma, vld1q_f32(z + i));
      mb = vmaxq_f32(mb, vld1q_f32(z + width + i));
      mc = vmaxq_f32(mc, vld1q_f32(z + 2 * width + i));
      md = vmaxq_f32(md, vld1q_f32(z + 3 * width + i));
    }
    auto a = vdupq_n_f32(vmaxvq_f32(ma)), b = vdupq_n_f32(vmaxvq_f32(mb)),
         c = vdupq_n_f32(vmaxvq_f32(mc)), d = vdupq_n_f32(vmaxvq_f32(md));
    float32x4_t sa = {}, sb = {}, sc = {}, sd = {};
    for (int i = 0; i < width; i += 4) {
      auto x = expo((vld1q_f32(z + i) - a) * .125f),
           y = expo((vld1q_f32(z + width + i) - b) * .125f);
      auto u = expo((vld1q_f32(z + 2 * width + i) - c) * .125f),
           v = expo((vld1q_f32(z + 3 * width + i) - d) * .125f);
      sa += x;
      sb += y;
      sc += u;
      sd += v;
      vst1q_f32(z + i, x);
      vst1q_f32(z + width + i, y);
      vst1q_f32(z + 2 * width + i, u);
      vst1q_f32(z + 3 * width + i, v);
    }
    float fa = 1 / vaddvq_f32(sa), fb = 1 / vaddvq_f32(sb),
          fc = 1 / vaddvq_f32(sc), fd = 1 / vaddvq_f32(sd);
    for (int i = 0; i < width; i += 4)
      transpose4(dst + i * 32 + j, 32, vld1q_f32(z + i) * fa,
                 vld1q_f32(z + width + i) * fb,
                 vld1q_f32(z + 2 * width + i) * fc,
                 vld1q_f32(z + 3 * width + i) * fd);
  }
}
static void attprep(const float *x, const float *bias, float *qkv, int n,
                    int nw) {
  parallel(6 * (n / 32), nw, [=](int p, int e) {
    for (int ix = p; ix < e; ix++) {
      int h = ix / (n / 32), i = (ix % (n / 32)) * 32;
      auto t = x + i * 1152 + h * 64;
      auto w = qkv + h * 192 * n;
      for (int a = 0; a < 2; a++) {
        auto r = t + 384 * a;
        auto dst = w + a * 64 * n + i * 64;
        for (int j = 0; j < 32; j += 4) {
          for (int k = 0; k < 64; k += 4) {
            auto z = r + j * 1152 + k;
            auto b = vld1q_f32(bias + h * 64 + 384 * a + k);
            transpose4(dst + k * 32 + j, 32, vld1q_f32(z) + b,
                       vld1q_f32(z + 1152) + b, vld1q_f32(z + 2304) + b,
                       vld1q_f32(z + 3456) + b);
          }
        }
      }
      for (int j = 0; j < 32; j++) {
        auto v = t + j * 1152 + 768;
        for (int k = 0; k < 64; k += 4)
          vst1q_f32(w + 128 * n + (k / 32) * n * 32 + (i + j) * 32 + k % 32,
                    vld1q_f32(v + k) + vld1q_f32(bias + h * 64 + 768 + k));
      }
    }
  });
}
static void satt(const float *x, const float *bias, float *qkv, float *out,
                 float *tmp, const float *mask, int n, int tile, int nw) {
  attprep(x, bias, qkv, n, nw);
  int nc = (n + tile - 1) / tile;
  dispatch_apply(
      nw, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
      ^(size_t worker) {
        float *s = tmp + worker * 2 * tile * n;
        float *pack = s + tile * n;
        for (int r = worker; r < nc * 6; r += nw) {
          int head = r / nc, i = (r % nc) * tile, m = std::min(tile, n - i);
          auto q = qkv + head * n * 192;
          gmm(q + i * 64, q + 64 * n, s, m, n, 64, n);
          if (mask)
            for (int a = 0; a < m; a++)
              for (int j = 0; j < n; j++)
                s[a * n + j] += mask[j];
          for (int a = 0; a < m; a += 32)
            softpack(s + a * n, pack + a * n, n);
          gmm(pack, q + 128 * n, out + i * 384 + head * 64, m, 64, n, 384);
        }
      });
}
static inline float32x4_t gelu(float32x4_t x) {
  auto t =
      vdivq_f32(vdupq_n_f32(1), vdupq_n_f32(1) + vabsq_f32(x) * .23164189f);
  auto r = vdupq_n_f32(1.061405429f) * t - 1.453152027f;
  r = r * t + 1.421413741f;
  r = r * t - .284496736f;
  r = r * t + .254829592f;
  r = r * t * expo(x * x * (-.5f)) * .5f;
  return x * vbslq_f32(vcltzq_f32(x), r, vdupq_n_f32(1.f) - r);
}
static void normpack(float *h, const float *skip, const float *bias,
                     const float *gain, const float *shift, float *dst, int n,
                     int nw) {
  parallel(n / 32, nw, [=](int p, int e) {
    for (int i = p * 32; i < e * 32; i += 4) {
      float means[4], invs[4];
      for (int a = 0; a < 4; a++) {
        auto x = h + (i + a) * 384;
        float s = 0;
        if (skip) {
          auto f = skip + (i + a) * 384;
          for (int j = 0; j < 384; j++)
            x[j] += f[j] + bias[j];
        }
        for (int j = 0; j < 384; j++)
          s += x[j];
        float m = s / 384, v = 0;
        for (int j = 0; j < 384; j++)
          v += (x[j] - m) * (x[j] - m);
        means[a] = m;
        invs[a] = 1.f / sqrtf(v / 384 + 1.e-5f);
      }
      for (int k = 0; k < 384; k += 4) {
        auto g = vld1q_f32(gain + k), d = vld1q_f32(shift + k);
        auto r = h + i * 384 + k;
        auto at = [&](int a) {
          return (vld1q_f32(r + 384 * a) - means[a]) * invs[a] * g + d;
        };
        transpose4(dst + (i / 32) * 32 * 384 + (i % 32) + 32 * k, 32, at(0),
                   at(1), at(2), at(3));
      }
    }
  });
}
static void gelupack(const float *src, const float *b, float *dst, int n,
                     int nw) {
  parallel(n / 32, nw, [=](int p, int e) {
    for (int i = p * 32; i < e * 32; i += 4) {
      for (int k = 0; k < 1536; k += 4) {
        auto r = src + i * 1536 + k;
        auto bias = vld1q_f32(b + k);
        auto at = [&](int a) { return gelu(vld1q_f32(r + 1536 * a) + bias); };
        transpose4(dst + (i / 32) * 32 * 1536 + (i % 32) + 32 * k, 32, at(0),
                   at(1), at(2), at(3));
      }
    }
  });
}
static void transpose(const float *src, float *dst, int n, int nw) {
  parallel(n / 32, nw, [=](int p, int e) {
    for (int i = p * 32; i < e * 32; i += 4) {
      for (int k = 0; k < 384; k += 4) {
        auto r = src + i * 384 + k;
        transpose4(dst + (i / 32) * 32 * 384 + (i % 32) + 32 * k, 32,
                   vld1q_f32(r), vld1q_f32(r + 384), vld1q_f32(r + 768),
                   vld1q_f32(r + 1152));
      }
    }
  });
}
struct Pair {
  const float *w, *b;
};
struct Enc {
  Pair ln, qkv, proj, mln, up, down;
};
struct Stack {
  Enc layers[4];
  Pair last, cross;
};
// Evaluate residual projections and MLP in local time windows. Each window
// can be completed independently after all attention scores have been used.
static inline void localff(const Enc &l, float *h, const float *src, float *a,
                           float *b, const Pair &next, int n, int nw,
                           int tile) {
  int nc = (n + tile - 1) / tile;
  dispatch_apply(nw, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(size_t thread) {
                   for (int u = thread; u < nc; u += nw) {
                     int i = u * tile, m = std::min(tile, n - i);
                     auto y = h + i * 384;
                     auto q = a + i * 1536;
                     auto z = b + i * 1536;
                     transpose(src + i * 384, q, m, 1);
                     gmm(q, l.proj.w, z, m, 384, 384, 384);
                     normpack(y, z, l.proj.b, l.mln.w, l.mln.b, q, m, 1);
                     gmm(q, l.up.w, z, m, 1536, 384, 1536);
                     gelupack(z, l.up.b, q, m, 1);
                     gmm(q, l.down.w, z, m, 384, 1536, 384);
                     normpack(y, z, l.down.b, next.w, next.b, q, m, 1);
                   }
                 });
}
static_assert(sizeof(Stack) == 52 * sizeof(void *));
extern "C" void streamenc(const Stack *weights, float *h, float *work,
                          float *tmp, const float *mask, float *kv, int n,
                          int valid, int nw, int tile, int ft) {
  float *a = work, *b = work + n * 1536, *c = work + n * 3072;
  normpack(h, nullptr, nullptr, weights->layers[0].ln.w,
           weights->layers[0].ln.b, a, n, nw);
  int nc = (n + ft - 1) / ft;
  for (int i = 0; i < 4; i++) {
    const auto &l = weights->layers[i];
    if (i == 0)
      product(a, l.qkv.w, b, n, 1152, 384, nw);
    else
      parallel(nc, nw, [=](int p, int e) {
        for (int u = p; u < e; u++) {
          int j = ft * u;
          gmm(a + j * 1536, l.qkv.w, b + j * 1152, std::min(ft, n - j), 1152,
              384, 1152);
        }
      });
    satt(b, l.qkv.b, a, c, tmp, mask, n, tile, nw);
    const auto &next = i == 3 ? weights->last : weights->layers[i + 1].ln;
    localff(l, h, c, a, b, next, n, nw, ft);
  }
  auto wc = weights->cross.w, bc = weights->cross.b;
  parallel(48, nw, [=](int p, int e) {
    for (int head = p; head < e; head++) {
      auto y = kv + head * valid * 64;
      auto W = wc + head * 64 * 384;
      for (int i = 0; i < n; i += ft) {
        auto x = a + i * 1536;
        int m = std::min(ft, valid - i);
        int stop = m / 32 * 32;
        if (stop)
          gmm(x, W, y + i * 64, stop, 64, 384, 64);
        if (stop < m) {
          alignas(64) float rem[32 * 64];
          gmm(x + stop * 384, W, rem, 32, 64, 384, 64);
          memcpy(y + (i + stop) * 64, rem, (m - stop) * 64 * sizeof(float));
        }
        for (int j = i; j < i + m; j++)
          for (int k = 0; k < 64; k++)
            y[j * 64 + k] += bc[head * 64 + k];
      }
    }
  });
}
