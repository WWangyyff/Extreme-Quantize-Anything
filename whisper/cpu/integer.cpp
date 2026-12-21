// Reuse V3's CPU-only non-linear ops and attention, including masking.
#include "sme.cpp"
struct IW {
  const int8_t *code;
  const float *scale;
};
struct IA {
  int8_t *code;
  float *scale;
};
static inline IA cut(IA a, int i, int k, int g) {
  return {a.code + i * k, a.scale + i * (k / g)};
}
// Packed input is [M/32,K,32]. Each SMOPA lane consumes four adjacent K bytes.
static inline void quant(const float *x, IA a, int m, int k, int g) {
  for (int i = 0; i < m; i += 32) {
    auto p = x + i * k;
    for (int h = 0; h < k; h += g) {
      for (int j = 0; j < 32; j += 8) {
        float32x4_t u = vdupq_n_f32(1.e-16f), v = u, r = u, s = u;
        for (int l = h; l < h + g; l += 2) {
          auto b = p + 32 * l + j;
          u = vmaxq_f32(u, vabsq_f32(vld1q_f32(b)));
          v = vmaxq_f32(v, vabsq_f32(vld1q_f32(b + 4)));
          r = vmaxq_f32(r, vabsq_f32(vld1q_f32(b + 32)));
          s = vmaxq_f32(s, vabsq_f32(vld1q_f32(b + 36)));
        }
        u = vmaxq_f32(u, r);
        v = vmaxq_f32(v, s);
        auto sc =
            a.scale + (i + j) / 16 * (16 * (k / g)) + (h / g) * 16 + j % 16;
        vst1q_f32(sc, u * (1.f / 127));
        vst1q_f32(sc + 4, v * (1.f / 127));
        auto mx = vdupq_n_f32(127);
        asm("fdiv %0.4s,%1.4s,%0.4s" : "+w"(u) : "w"(mx));
        asm("fdiv %0.4s,%1.4s,%0.4s" : "+w"(v) : "w"(mx));
        for (int l = h; l < h + g; l += 4) {
          int8x8x4_t q;
#pragma clang loop unroll(full)
          for (int t = 0; t < 4; t++) {
            auto b = p + 32 * (l + t) + j;
            auto lo = vcvtnq_s32_f32(vld1q_f32(b) * u);
            auto hi = vcvtnq_s32_f32(vld1q_f32(b + 4) * v);
            q.val[t] = vmovn_s16(vcombine_s16(vmovn_s32(lo), vmovn_s32(hi)));
          }
          vst4_s8(a.code + (i + j) / 16 * (16 * k) + 16 * l + (j % 16) * 4, q);
        }
      }
    }
  }
}
// 16x16 accumulator kept in vector registers across groups.
__arm_new("za") __arm_locally_streaming static void grouped(IA a, IW b,
                                                            float *c, int m,
                                                            int n, int k, int g,
                                                            int ld) {
  auto pg = svptrue_b32();
  auto pb = svptrue_b8();
  int ng = k / g;
  for (int i = 0; i < m; i += 16)
    for (int j = 0; j < n; j += 16) {
#define EACH(F)                                                                \
  F(0)                                                                         \
  F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14)   \
      F(15)
#define CLEAR(R) auto acc##R = svdup_f32(0);
      EACH(CLEAR)
      for (int h = 0; h < ng; h++) {
        auto x = a.code + i * k + h * g * 16;
        auto y = b.code + j * k + h * g * 16;
        svzero_za();
#pragma clang loop unroll_count(4)
        for (int t = 0; t < g; t += 4) {
          svmopa_za32_s8_m(0, pb, pb, svld1_s8(pb, x + t * 16),
                           svld1_s8(pb, y + t * 16));
        }
        auto ws = svld1_f32(pg, b.scale + j * ng + h * 16);
        auto xs = a.scale + i * ng + h * 16;
#define ROW(R)                                                                 \
  {                                                                            \
    auto z = svread_hor_za32_s32_m(svdup_s32(0), pg, 0, R);                    \
    auto v = svcvt_f32_s32_x(pg, z);                                           \
    acc##R = svmla_f32_x(pg, acc##R, v, svmul_n_f32_x(pg, ws, xs[R]));         \
  }
        EACH(ROW)
      }
#define STORE(R) svst1_f32(pg, c + (i + R) * ld + j, acc##R);
      EACH(STORE)
    }
}
// Single scale per output and token for the optional re-quantized W8 control.
__arm_new("za") __arm_locally_streaming static void whole(IA a, IW b, float *c,
                                                          int m, int n, int k,
                                                          int ld) {
  auto pg = svptrue_b32();
  auto pb = svptrue_b8();
  for (int i = 0; i < m; i += 32)
    for (int j = 0; j < n; j += 32) {
      auto x = a.code + i * k;
      auto y = b.code + j * k;
      svzero_za();
#pragma clang loop unroll_count(4)
      for (int t = 0; t < k; t += 4) {
        auto u = svld1_s8(pb, x + t * 16),
             v = svld1_s8(pb, x + t * 16 + k * 16);
        auto d = svld1_s8(pb, y + t * 16),
             e = svld1_s8(pb, y + t * 16 + k * 16);
        svmopa_za32_s8_m(0, pb, pb, u, d);
        svmopa_za32_s8_m(1, pb, pb, u, e);
        svmopa_za32_s8_m(2, pb, pb, v, d);
        svmopa_za32_s8_m(3, pb, pb, v, e);
      }
      auto w0 = svld1_f32(pg, b.scale + j),
           w1 = svld1_f32(pg, b.scale + j + 16);
#pragma clang loop unroll(full)
      for (int r = 0; r < 16; r++) {
#define PART(Z, I, J, W)                                                       \
  {                                                                            \
    auto z = svread_hor_za32_s32_m(svdup_s32(0), pg, Z, r);                    \
    auto v = svcvt_f32_s32_x(pg, z);                                           \
    svst1_f32(pg, c + (i + r + I) * ld + j + J,                                \
              svmul_f32_x(pg, v, svmul_n_f32_x(pg, W, a.scale[i + r + I])));   \
  }
        PART(0, 0, 0, w0)
        PART(1, 0, 16, w1) PART(2, 16, 0, w0) PART(3, 16, 16, w1)
      }
    }
}
// Exactly preserve integer group scales by splitting (code-zero) * scale8
// into high * 16 + low. Both dot products use the same token activation.
__arm_new("za") __arm_locally_streaming static void splitdot(IA a, IW b,
                                                             float *c, int m,
                                                             int n, int k,
                                                             int ld) {
  auto pg = svptrue_b32();
  auto pb = svptrue_b8();
  for (int i = 0; i < m; i += 32)
    for (int j = 0; j < n; j += 16) {
      auto x = a.code + i * k;
      auto y = b.code + j * k * 2;
      svzero_za();
#pragma clang loop unroll_count(4)
      for (int t = 0; t < k; t += 4) {
        auto u = svld1_s8(pb, x + t * 16),
             v = svld1_s8(pb, x + t * 16 + k * 16);
        auto d = svld1_s8(pb, y + t * 16),
             e = svld1_s8(pb, y + t * 16 + k * 16);
        svmopa_za32_s8_m(0, pb, pb, u, d);
        svmopa_za32_s8_m(1, pb, pb, u, e);
        svmopa_za32_s8_m(2, pb, pb, v, d);
        svmopa_za32_s8_m(3, pb, pb, v, e);
      }
      auto w0 = svld1_f32(pg, b.scale + j);
#pragma clang loop unroll(full)
      for (int r = 0; r < 16; r++) {
#define SPLIT(Z, I)                                                            \
  {                                                                            \
    auto l = svread_hor_za32_s32_m(svdup_s32(0), pg, Z, r);                    \
    auto h = svread_hor_za32_s32_m(svdup_s32(0), pg, Z + 1, r);                \
    auto z = svadd_s32_x(pg, l, svlsl_n_s32_x(pg, h, 4));                      \
    auto v = svcvt_f32_s32_x(pg, z);                                           \
    svst1_f32(pg, c + (i + r + I) * ld + j,                                    \
              svmul_f32_x(pg, v, svmul_n_f32_x(pg, w0, a.scale[i + r + I])));  \
  }
        SPLIT(0, 0) SPLIT(2, 16)
      }
    }
}
static inline void mul(IA a, IW b, float *c, int m, int n, int k, int g, int ld,
                       bool split = false) {
  if (split)
    splitdot(a, b, c, m, n, k, ld);
  else if (g == k)
    whole(a, b, c, m, n, k, ld);
  else
    grouped(a, b, c, m, n, k, g, ld);
}
extern "C" void testmul(const float *x, IA *a, IW *b, float *c, int m, int n,
                        int k, int g, int rep) {
  for (int i = 0; i < rep; i++) {
    quant(x, *a, m, k, g < 0 ? k : g);
    mul(*a, *b, c, m, n, k, g < 0 ? k : g, n, g < 0);
  }
}
struct IL {
  Pair ln;
  IW qkv;
  const float *qb;
  IW proj;
  const float *pb;
  Pair mln;
  IW up;
  const float *ub;
  IW down;
  const float *db;
};
struct Model {
  IL layers[4];
  Pair last;
  IW cross;
  const float *cb;
};
static_assert(sizeof(Model) == 69 * sizeof(void *));
extern "C" void intenc(const Model *weights, float *h, float *work, float *tmp,
                       const float *mask, float *kv, int n, int valid, int nw,
                       int tile, int ft, int8_t *act, float *scales, int grp) {
  float *a = work, *b = work + n * 1536, *c = work + n * 3072;
  bool split = grp < 0;
  int g = grp > 0 ? grp : 384, big = grp > 0 ? grp : 1536;
  IA shared{act, scales};
  int nc = (n + ft - 1) / ft;
  normpack(h, nullptr, nullptr, weights->layers[0].ln.w,
           weights->layers[0].ln.b, a, n, nw);
  for (int i = 0; i < 4; i++) {
    const auto &l = weights->layers[i];
    parallel(n / 32, nw, [=](int p, int e) {
      for (int u = p; u < e; u++) {
        int j = 32 * u;
        auto q = cut(shared, j, 384, g);
        if (!i)
          quant(a + j * 384, q, 32, 384, g);
        mul(q, l.qkv, b + j * 1152, 32, 1152, 384, g, 1152, split);
      }
    });
    satt(b, l.qb, a, c, tmp, mask, n, tile, nw);
    const auto &next = i == 3 ? weights->last : weights->layers[i + 1].ln;
    dispatch_apply(nw, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t thread) {
                     for (int u = thread; u < nc; u += nw) {
                       int j = u * ft, m = std::min(ft, n - j);
                       auto y = h + j * 384;
                       auto q = a + j * 1536;
                       auto z = b + j * 1536;
                       // Local workspace is disjoint from the shared QKV input.
                       IA t{act + n * 384 + thread * ft * 1536,
                            scales + n * 384 / g + thread * ft * (1536 / big)};
                       transpose(c + j * 384, q, m, 1);
                       quant(q, t, m, 384, g);
                       mul(t, l.proj, z, m, 384, 384, g, 384, split);
                       normpack(y, z, l.pb, l.mln.w, l.mln.b, q, m, 1);
                       quant(q, t, m, 384, g);
                       mul(t, l.up, z, m, 1536, 384, g, 1536, split);
                       gelupack(z, l.ub, q, m, 1);
                       quant(q, t, m, 1536, big);
                       mul(t, l.down, z, m, 384, 1536, big, 384, split);
                       normpack(y, z, l.db, next.w, next.b, q, m, 1);
                       quant(q, cut(shared, j, 384, g), m, 384, g);
                     }
                   });
  }
  auto bc = weights->cb;
  parallel(48, nw, [=](int p, int e) {
    for (int head = p; head < e; head++) {
      auto y = kv + head * valid * 64;
      IW W{weights->cross.code + head * 64 * 384 * (split ? 2 : 1),
           weights->cross.scale + head * 64 * (384 / g)};
      for (int i = 0; i < n; i += ft) {
        int m = std::min(ft, valid - i);
        int stop = m / 32 * 32;
        if (stop)
          mul(cut(shared, i, 384, g), W, y + i * 64, stop, 64, 384, g, 64,
              split);
        if (stop < m) {
          alignas(64) float rem[32 * 64];
          mul(cut(shared, i + stop, 384, g), W, rem, 32, 64, 384, g, 64, split);
          memcpy(y + (i + stop) * 64, rem, (m - stop) * 64 * sizeof(float));
        }
        for (int j = i; j < i + m; j++)
          for (int k = 0; k < 64; k++)
            y[j * 64 + k] += bc[head * 64 + k];
      }
    }
  });
}
