// The two small encoders share D=384, head_dim=64, 6 heads, MLP width 1536.
// Reuse the M5 matrix, attention, quantization and packing primitives.
#include "../../whisper/cpu/integer.cpp"
struct Map {
  const void *w;
  const float *s, *b;
};
struct DB {
  Pair ln1, ln2;
  Map qkv, proj, up, down;
  const float *ls1, *ls2;
};
static_assert(sizeof(DB) == 18 * sizeof(void *));
constexpr int tile = 64;
static void linear(const float *pack, const Map &w, float *dst, int m, int n,
                   int k, IA tmp) {
  if (!w.s)
    gmm(pack, (const float *)w.w, dst, m, n, k, n);
  else {
    quant(pack, tmp, m, k, k);
    whole(tmp, {(const int8_t *)w.w, w.s}, dst, m, n, k, n);
  }
}
// LayerScale must multiply the bias as well. Normalization epsilon is DINO's.
static void update(float *h, const float *residual, const float *bias,
                   const float *gamma, const Pair &ln, float *a, int m) {
  for (int i = 0; i < m; i += 4) {
    float mean[4], inv[4];
    for (int r = 0; r < 4; r++) {
      auto x = h + (i + r) * 384;
      float s = 0;
      if (residual) {
        auto v = residual + (i + r) * 384;
        for (int p = 0; p < 384; p++)
          x[p] += (v[p] + bias[p]) * gamma[p];
      }
      for (int p = 0; p < 384; p++)
        s += x[p];
      float mu = s / 384, var = 0;
      for (int p = 0; p < 384; p++)
        var += (x[p] - mu) * (x[p] - mu);
      mean[r] = mu;
      inv[r] = 1 / sqrtf(var / 384 + 1.e-6f);
    }
    for (int p = 0; p < 384; p += 4) {
      auto x = h + i * 384 + p;
      auto w = vld1q_f32(ln.w + p), b = vld1q_f32(ln.b + p);
      auto at = [&](int r) {
        return (vld1q_f32(x + r * 384) - mean[r]) * inv[r] * w + b;
      };
      transpose4(a + (i / 32) * 32 * 384 + (i % 32) + 32 * p, 32, at(0), at(1),
                 at(2), at(3));
    }
  }
}
extern "C" void vit(const DB *layers, float *h, float *work, float *scratch,
                    const float *mask, float *taps, int n, int nw,
                    int8_t *codes, float *scales) {
  auto a = work, b = work + n * 1536, c = work + n * 3072;
  int nc = (n + tile - 1) / tile;
  for (int u = 0; u < 12; u++) {
    auto l = layers + u;
    parallel(nc, nw, [=](int f, int e) {
      for (int z = f; z < e; z++) {
        int i = z * tile, m = std::min(tile, n - i);
        auto x = a + i * 1536;
        if (!u)
          update(h + i * 384, nullptr, nullptr, nullptr, l->ln1, x, m);
        linear(x, l->qkv, b + i * 1152, m, 1152, 384,
               {codes + i * 384, scales + i});
      }
    });
    satt(b, l->qkv.b, a, c, scratch, mask, n, tile, nw);
    dispatch_apply(nw, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t t) {
                     IA temp{codes + t * tile * 1536, scales + t * tile};
                     for (int z = t; z < nc; z += nw) {
                       int i = z * tile, m = std::min(tile, n - i);
                       auto x = a + i * 1536, y = b + i * 1536,
                            skip = h + i * 384;
                       transpose(c + i * 384, x, m, 1);
                       linear(x, l->proj, y, m, 384, 384, temp);
                       update(skip, y, l->proj.b, l->ls1, l->ln2, x, m);
                       linear(x, l->up, y, m, 1536, 384, temp);
                       gelupack(y, l->up.b, x, m, 1);
                       linear(x, l->down, y, m, 384, 1536, temp);
                       if (u < 11)
                         update(skip, y, l->down.b, l->ls2, l[1].ln1, x, m);
                       else
                         for (int j = 0; j < m; j++)
                           for (int p = 0; p < 384; p++)
                             skip[j * 384 + p] +=
                                 (y[j * 384 + p] + l->down.b[p]) * l->ls2[p];
                       if ((u + 1) % 3 == 0)
                         memcpy(taps + (u / 3 * n + i) * 384, skip,
                                m * 384 * sizeof(float));
                     }
                   });
  }
}
// FP32 convolution streams 32 adjacent pixels directly from each input channel.
// Rows have a zero halo of one pixel plus 31 tail elements for unmasked loads.
// Skip the full-resolution 32-channel output when followed by ReLU and a 1x1
// head.
__arm_new("za") __arm_locally_streaming static void convrows(
    const float *src, const float *weight, const float *bias, float *dst,
    int height, int width, int cin, int cout, int first, int last,
    const float *head, float lastbias) {
  auto pg = svptrue_b32();
  int stride = width + 33, plane = (height + 2) * stride;
  for (int row = first; row < last; row++)
    for (int col = 0; col < width; col += 32) {
      auto pl = svwhilelt_b32_s32(col, width),
           pr = svwhilelt_b32_s32(col + 16, width);
      for (int oc = 0; oc < cout; oc += 32) {
        auto w = weight + oc * cin * 9;
        svzero_za();
        for (int ic = 0; ic < cin; ic++) {
          auto base = src + ic * plane + row * stride + col;
#pragma clang loop unroll(full)
          for (int u = 0; u < 9; u++) {
            auto x = base + (u / 3) * stride + u % 3;
            auto a = svld1_f32(pg, w + u * 32),
                 b = svld1_f32(pg, w + u * 32 + 16);
            auto l = svld1_f32(pg, x), r = svld1_f32(pg, x + 16);
            svmopa_za32_f32_m(0, pg, pg, a, l);
            svmopa_za32_f32_m(1, pg, pg, a, r);
            svmopa_za32_f32_m(2, pg, pg, b, l);
            svmopa_za32_f32_m(3, pg, pg, b, r);
          }
          w += 9 * 32;
        }
        auto sum0 = svdup_f32(lastbias), sum1 = sum0;
        for (int j = 0; j < 16; j++) {
#define READOUT(A, B, I)                                                       \
  {                                                                            \
    int ch = oc + j + I;                                                       \
    auto dl = svadd_n_f32_x(pg, svread_hor_za32_f32_m(svdup_f32(0), pg, A, j), \
                            bias[ch]);                                         \
    auto dr = svadd_n_f32_x(pg, svread_hor_za32_f32_m(svdup_f32(0), pg, B, j), \
                            bias[ch]);                                         \
    if (head) {                                                                \
      sum0 = svmla_n_f32_x(pg, sum0, svmax_n_f32_x(pg, dl, 0), head[ch]);      \
      sum1 = svmla_n_f32_x(pg, sum1, svmax_n_f32_x(pg, dr, 0), head[ch]);      \
    } else {                                                                   \
      auto y = dst + (ch * height + row) * width + col;                        \
      svst1_f32(pl, y, dl);                                                    \
      if (col + 16 < width)                                                    \
        svst1_f32(pr, y + 16, dr);                                             \
    }                                                                          \
  }
          READOUT(0, 1, 0)
          READOUT(2, 3, 16)
#undef READOUT
        }
        if (head) {
          auto y = dst + row * width + col;
          svst1_f32(pl, y, svmax_n_f32_x(pg, sum0, 0));
          if (col + 16 < width)
            svst1_f32(pr, y + 16, svmax_n_f32_x(pg, sum1, 0));
        }
      }
    }
}
extern "C" void conv(const float *src, const float *weight, const float *bias,
                     float *dst, int h, int w, int ci, int co,
                     const float *last, float b) {
  parallel(h, 10, [=](int f, int e) {
    convrows(src, weight, bias, dst, h, w, ci, co, f, e, last, b);
  });
}
