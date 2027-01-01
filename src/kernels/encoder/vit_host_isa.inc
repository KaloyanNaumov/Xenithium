// Xenithium · the inner loops of vit_host.cpp for one instruction set. Included once per set, with XEN_VIT_NS (the
// namespace) and XEN_VIT_TARGET (the functions' target attribute) set. That namespace defines V, its kLanes floats, the
// kLanes16 registers of V for 16 of them, and the helpers on V: load / load_bf16 / store / set1 / fmadd / add / sub / mul /
// div / max_of / round_of / scale2 / zero_below.

namespace XEN_VIT_NS {

// 16 floats
struct V16 {
  V r[kLanes16];
};

#define XEN_EACH for (int i = 0; i < kLanes16; ++i)
XEN_VIT_TARGET inline V16 load16(const float *p) {
  V16 x;
  XEN_EACH x.r[i] = load(p + i * kLanes);
  return x;
}
XEN_VIT_TARGET inline void store16(float *p, const V16 &x) { XEN_EACH store(p + i * kLanes, x.r[i]); }

// e^x of each lane: x = n ln 2 + r, a degree 6 polynomial in r, times 2^n (relative error 2e-7). 0 below -87;
// for x up to 88 only.
XEN_VIT_TARGET inline V exp_of(V x) {
  const V n = round_of(mul(x, set1(1.44269504088896341f)));
  V r = fmadd(n, set1(-0.693359375f), x);
  r = fmadd(n, set1(2.12194440e-4f), r);
  V p = set1(1.9875691500e-4f);
  for (const float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f}) p = fmadd(p, r, set1(c));
  p = fmadd(mul(r, r), p, add(r, set1(1.f)));
  return zero_below(x, -87.f, scale2(p, n));
}

// c [R][16] (+)= a [R][kc] . w [kc][16]: each element adds its products in the order of k.
template <int R>
XEN_VIT_TARGET inline void strip(int kc, const float *a, size_t lda, const float *w, float *c, size_t ldc, bool first) {
  V acc[R][kLanes16];
  for (int r = 0; r < R; ++r) XEN_EACH acc[r][i] = first ? set1(0.f) : load(c + static_cast<size_t>(r) * ldc + i * kLanes);
  for (int k = 0; k < kc; ++k, w += kVitHostPanel) {
    V wv[kLanes16];
    XEN_EACH wv[i] = load(w + i * kLanes);
#pragma GCC unroll 16
    for (int r = 0; r < R; ++r) {
      const V x = set1(a[static_cast<size_t>(r) * lda + static_cast<size_t>(k)]);
      XEN_EACH acc[r][i] = fmadd(x, wv[i], acc[r][i]);
    }
  }
  for (int r = 0; r < R; ++r) XEN_EACH store(c + static_cast<size_t>(r) * ldc + i * kLanes, acc[r][i]);
}
template <int R>
XEN_VIT_TARGET void strip_tail(int rows, int kc, const float *a, size_t lda, const float *w, float *c, size_t ldc, bool first) {
  if constexpr (R > 0) {
    if (rows == R) strip<R>(kc, a, lda, w, c, ldc, first);
    else strip_tail<R - 1>(rows, kc, a, lda, w, c, ldc, first);
  }
}
XEN_VIT_TARGET void product(int rows, int kc, const float *a, size_t lda, const float *w, float *c, size_t ldc, bool first) {
  int r = 0;
  for (; r + kStripRows <= rows; r += kStripRows) strip<kStripRows>(kc, a + static_cast<size_t>(r) * lda, lda, w, c + static_cast<size_t>(r) * ldc, ldc, first);
  strip_tail<kStripRows - 1>(rows - r, kc, a + static_cast<size_t>(r) * lda, lda, w, c + static_cast<size_t>(r) * ldc, ldc, first);
}

// x / (1 + e^(-2u)), u = sqrt(2 / pi) (x + 0.044715 x^3): gelu with tanh, without its cancellation at negative x.
// u is held at -43: the quotient is 0 to any sum by then, and exp_of ends at 88.
XEN_VIT_TARGET void gelu_tanh(float *x) {
  V16 v = load16(x);
  XEN_EACH {
    const V c = v.r[i], u = mul(set1(0.7978845608028654f), fmadd(mul(mul(c, c), c), set1(0.044715f), c));
    v.r[i] = div(c, add(set1(1.f), exp_of(mul(max_of(u, set1(-43.f)), set1(-2.f)))));
  }
  store16(x, v);
}

XEN_VIT_TARGET void add_to(float *x, const float *y) {
  V16 v = load16(x);
  const V16 w = load16(y);
  XEN_EACH v.r[i] = add(v.r[i], w.r[i]);
  store16(x, v);
}

XEN_VIT_TARGET void widen(const uint16_t *b, size_t n, float *f) {  // n: whole 16s
  for (size_t j = 0; j < n; j += kLanes) store(f + j, load_bf16(b + j));
}

// p [n] (whole 16s; the last ones may be padding at -inf) = softmax(scale s)
XEN_VIT_TARGET void softmax(float *s, int n, float scale) {
  V16 top, sum;
  XEN_EACH top.r[i] = set1(-INFINITY), sum.r[i] = set1(0.f);
  for (int j = 0; j < n; j += 16) {
    V16 x = load16(s + j);
    XEN_EACH x.r[i] = mul(x.r[i], set1(scale)), top.r[i] = max_of(top.r[i], x.r[i]);
    store16(s + j, x);
  }
  float lane[16];
  store16(lane, top);
  const V m = set1(*std::max_element(lane, lane + 16));
  for (int j = 0; j < n; j += 16) {
    V16 x = load16(s + j);
    XEN_EACH x.r[i] = exp_of(sub(x.r[i], m)), sum.r[i] = add(sum.r[i], x.r[i]);
    store16(s + j, x);
  }
  store16(lane, sum);
  float total = 0;
  for (const float l : lane) total += l;
  const V inv = set1(1.f / total);
  for (int j = 0; j < n; j += 16) {
    V16 x = load16(s + j);
    XEN_EACH x.r[i] = mul(x.r[i], inv);
    store16(s + j, x);
  }
}

XEN_VIT_TARGET void norm_row(int n, const float *x, const float *gamma, const float *beta, float eps, float *y) {
  // the mean, then the mean square of what is left: 16 lanes each, their sums in double
  const int whole = n / 16 * 16;
  const auto sum_of = [&](const V16 &v, auto &&rest) XEN_VIT_TARGET {
    float lane[16];
    store16(lane, v);
    double t = 0;
    for (const float l : lane) t += l;
    for (int j = whole; j < n; ++j) t += rest(j);
    return t;
  };
  V16 s;
  XEN_EACH s.r[i] = set1(0.f);
  for (int j = 0; j < whole; j += 16) XEN_EACH s.r[i] = add(s.r[i], load(x + j + i * kLanes));
  const float mean = static_cast<float>(sum_of(s, [&](int j) { return static_cast<double>(x[j]); }) / n);
  XEN_EACH s.r[i] = set1(0.f);
  for (int j = 0; j < whole; j += 16) XEN_EACH {
      const V d = sub(load(x + j + i * kLanes), set1(mean));
      s.r[i] = fmadd(d, d, s.r[i]);
    }
  const float var = static_cast<float>(sum_of(s, [&](int j) { return static_cast<double>(x[j] - mean) * (x[j] - mean); }) / n);
  const float inv = 1.f / std::sqrt(var + eps);
  for (int j = 0; j < whole; j += 16) XEN_EACH {
      const int at = j + i * kLanes;
      store(y + at, fmadd(mul(mul(sub(load(x + at), set1(mean)), set1(inv)), load(gamma + at)), set1(1.f), load(beta + at)));
    }
  for (int j = whole; j < n; ++j) y[j] = std::fma((x[j] - mean) * inv * gamma[j], 1.f, beta[j]);
}
#undef XEN_EACH

constexpr Ops kOps{.product = product, .gelu_tanh = gelu_tanh, .add_to = add_to, .widen = widen, .softmax = softmax, .norm_row = norm_row};

}  // namespace XEN_VIT_NS
