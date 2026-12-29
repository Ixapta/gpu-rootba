// Float2 (double-single) arithmetic, overflow-proof norms and Lie-group maps.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "rootba_abi_v2.h"

#define FD __device__ __forceinline__
#define UNROLL _Pragma("unroll")

namespace rba {

using Size = std::size_t;

constexpr int kChunk = 1024;
constexpr int kCamChunk = 1024;
constexpr int kShortMaxObs = 8;
constexpr int kPcgBatchImplicit = 4;
constexpr int kPcgBatchDense = 8;
constexpr int kDenseMaxCameras = 512;
constexpr Size kDenseMaxPairs = 32000000ULL;

// ---------------- Exact 0-stack 0-.f64 Float2 (double-single) Core ----------------

struct Float2 {
  float hi, lo;
};

FD bool is_finite_f32(float v) { return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u; }

FD Float2 qts(float a, float b) {
  const float s = a + b;
  return {s, b - (s - a)};
}

FD Float2 two_sum(float a, float b) {
  const float s = a + b, v = s - a;
  return {s, (a - (s - v)) + (b - v)};
}

FD Float2 two_prod(float a, float b) {
  const float p = a * b;
  return {p, fmaf(a, b, -p)};
}

FD float mad(float a, float b, float c) { return fmaf(a, b, c); }

FD Float2 f2_neg(Float2 a) { return {-a.hi, -a.lo}; }

FD Float2 f2_add(Float2 a, Float2 b) {
  Float2 s = two_sum(a.hi, b.hi);
  const Float2 t = two_sum(a.lo, b.lo);
  s = qts(s.hi, s.lo + t.hi);
  return qts(s.hi, s.lo + t.lo);
}

FD Float2 f2_sub(Float2 a, Float2 b) { return f2_add(a, f2_neg(b)); }

FD Float2 f2_addf(Float2 a, float b) {
  const Float2 s = two_sum(a.hi, b);
  return qts(s.hi, s.lo + a.lo);
}

FD Float2 f2_mul(Float2 a, Float2 b) {
  const Float2 p = two_prod(a.hi, b.hi);
  const float t = fmaf(a.lo, b.hi, fmaf(a.hi, b.lo, a.lo * b.lo));
  return qts(p.hi, p.lo + t);
}

FD Float2 f2_mulf(Float2 a, float b) {
  const Float2 p = two_prod(a.hi, b);
  return qts(p.hi, fmaf(a.lo, b, p.lo));
}

FD Float2 f2_div(Float2 a, Float2 b) {
  const float q = a.hi / b.hi;
  const Float2 r = f2_mulf(b, q);
  return qts(q, ((a.hi - r.hi) + (a.lo - r.lo)) / b.hi);
}

FD Float2 f2_sqrt(Float2 a) {
  if (!(a.hi > 0.0f)) return {0.0f, 0.0f};
  const float s = sqrtf(a.hi);
  return qts(s, (fmaf(-s, s, a.hi) + a.lo) / (2.0f * s));
}

FD void add(float& s, float v) { s += v; }

// Fast Ogita-Rump-Oishi Dot2 accumulation (for inner reductions)
FD void add(Float2& s, Float2 v) {
  const Float2 h = two_sum(s.hi, v.hi);
  s = {h.hi, h.lo + (s.lo + v.lo)};
}

FD float shfl_xor(float x, int k) { return __shfl_xor_sync(~0u, x, k); }
FD Float2 shfl_xor(Float2 x, int k) { return {shfl_xor(x.hi, k), shfl_xor(x.lo, k)}; }

template <class T, int K>
FD void warp_sum(T (&t)[K]) {
  UNROLL for (int o = 16; o > 0; o /= 2) {
    UNROLL for (int k = 0; k < K; ++k) add(t[k], shfl_xor(t[k], o));
  }
}

FD int tri(int a, int b) { return a * (a + 1) / 2 + b; }

// Exact IEEE-754 Float2 Taylor constants for sin/cos (zero .f64 literals, zero stack)
FD Float2 f2_poly_S(Float2 w) {
  // S(w) = 1 + w(-1/3! + w(1/5! + w(-1/7! + w(1/9! + w(-1/11! + w(1/13! - w/15!))))))
  float tail = fmaf(w.hi, -7.64716373e-13f, 1.60590438e-10f);
  tail = fmaf(w.hi, tail, -2.50521084e-8f);
  Float2 acc = f2_addf(f2_mulf(w, tail), 0x1.71de3a0000000p-19f);
  acc = f2_add(acc, Float2{0.0f, 0x1.55b1cc0000000p-45f});
  acc = f2_add(f2_mul(w, acc), Float2{-0x1.a01a020000000p-13f, 0x1.7f97fa0000000p-39f});
  acc = f2_add(f2_mul(w, acc), Float2{0x1.1111120000000p-7f, -0x1.ddddde0000000p-32f});
  acc = f2_add(f2_mul(w, acc), Float2{-0x1.5555560000000p-3f, 0x1.5555560000000p-28f});
  return f2_addf(f2_mul(w, acc), 1.0f);
}

FD Float2 f2_poly_C(Float2 w) {
  // C(w) = 1 + w(-1/2! + w(1/4! + w(-1/6! + w(1/8! + w(-1/10! + w(1/12! + w(-1/14! + w/16!)))))))
  float tail = fmaf(w.hi, 4.77947733e-14f, -1.14707456e-11f);
  tail = fmaf(w.hi, tail, 2.08767570e-9f);
  tail = fmaf(w.hi, tail, -2.75573192e-7f);
  Float2 acc = f2_add(f2_mulf(w, tail), Float2{0x1.a01a020000000p-16f, -0x1.7f97fa0000000p-42f});
  acc = f2_add(f2_mul(w, acc), Float2{-0x1.6c16c20000000p-10f, 0x1.27d27e0000000p-35f});
  acc = f2_add(f2_mul(w, acc), Float2{0x1.5555560000000p-5f, -0x1.5555560000000p-30f});
  acc = f2_add(f2_mul(w, acc), Float2{-0.5f, 0.0f});
  return f2_addf(f2_mul(w, acc), 1.0f);
}

FD void f2_sincos(Float2 a, Float2& s_out, Float2& c_out) {
  const float k = rintf(a.hi * 0x1.45f3060000000p-1f);
  // 3-term Cody-Waite reduction by pi/2: 0x1.921fb6p+0, -0x1.777a5cp-25, -0x1.0p-49
  Float2 r = f2_sub(a, two_prod(k, 0x1.921fb60000000p+0f));
  r = f2_sub(r, two_prod(k, -0x1.777a5c0000000p-25f));
  r = f2_addf(r, k * 0x1.0000000000000p-49f);
  const Float2 w = f2_mul(r, r);
  const Float2 sr = f2_mul(r, f2_poly_S(w));
  const Float2 cr = f2_poly_C(w);
  const int q = int(k) & 3;
  const bool odd = (q == 1 || q == 3);
  const Float2 sa = odd ? cr : sr;
  const Float2 ca = odd ? sr : cr;
  s_out = (q >= 2) ? f2_neg(sa) : sa;
  c_out = (q == 1 || q == 2) ? f2_neg(ca) : ca;
}

// 47-bit Float2 atan2(y, x) via 1 Newton refinement on atan2f using f2_sincos (0 stack, 0 .f64).
FD Float2 f2_atan2(Float2 y, Float2 x) {
  const float a0 = atan2f(y.hi, x.hi);
  Float2 s, c;
  f2_sincos({a0, 0.0f}, s, c);
  const Float2 num = f2_sub(f2_mul(y, c), f2_mul(x, s));
  const Float2 den = f2_add(f2_mul(x, c), f2_mul(y, s));
  return f2_add({a0, 0.0f}, f2_div(num, den));
}

// Half-angle Float2 SO(3) exponential R = exp([w]_x), zero cancellation near 0, 0 stack, 0 .f64.
FD void so3_exp_f2(const Float2 (&w)[3], Float2 (&R)[9]) {
  const Float2 theta2 = f2_add(f2_add(f2_mul(w[0], w[0]), f2_mul(w[1], w[1])), f2_mul(w[2], w[2]));
  const Float2 half2 = f2_mulf(theta2, 0.25f);
  Float2 sig, c;
  if (half2.hi <= 0.6168f) {
    sig = f2_poly_S(half2);
    c = f2_poly_C(half2);
  } else {
    const Float2 h = f2_sqrt(half2);
    Float2 sh;
    f2_sincos(h, sh, c);
    sig = f2_div(sh, h);
  }
  const Float2 A = f2_mul(sig, c);
  const Float2 B = f2_mulf(f2_mul(sig, sig), 0.5f);

  // R = I + A*[w]_x + B*(w*w^T - theta2*I)
  const Float2 wx0 = {0.0f, 0.0f}, wx1 = f2_neg(w[2]), wx2 = w[1];
  const Float2 wx3 = w[2], wx4 = {0.0f, 0.0f}, wx5 = f2_neg(w[0]);
  const Float2 wx6 = f2_neg(w[1]), wx7 = w[0], wx8 = {0.0f, 0.0f};
  const Float2 cross[9] = {wx0, wx1, wx2, wx3, wx4, wx5, wx6, wx7, wx8};
  UNROLL for (int i = 0; i < 9; ++i) {
    const int r = i / 3, col = i % 3;
    const Float2 ww = f2_mul(w[r], w[col]);
    const Float2 twice = (r == col) ? f2_sub(ww, theta2) : ww;
    const Float2 term = f2_add(f2_mul(A, cross[i]), f2_mul(B, twice));
    R[i] = (r == col) ? f2_addf(term, 1.0f) : term;
  }
}

// Float2 SE(3) exponential [R | V] for small/general camera step w.
FD void se3_exp_f2(const Float2 (&w)[3], Float2 (&R)[9], Float2 (&V)[9]) {
  const Float2 theta2 = f2_add(f2_add(f2_mul(w[0], w[0]), f2_mul(w[1], w[1])), f2_mul(w[2], w[2]));
  const Float2 half2 = f2_mulf(theta2, 0.25f);
  Float2 sig, c;
  if (half2.hi <= 0.6168f) {
    sig = f2_poly_S(half2);
    c = f2_poly_C(half2);
  } else {
    const Float2 h = f2_sqrt(half2);
    Float2 sh;
    f2_sincos(h, sh, c);
    sig = f2_div(sh, h);
  }
  const Float2 A = f2_mul(sig, c);
  const Float2 B = f2_mulf(f2_mul(sig, sig), 0.5f);
  Float2 C;
  if (theta2.hi <= 0.01f) {
    // 1/6 - theta2/120 + theta2^2/5040
    const float tail = fmaf(theta2.hi, 1.98412698e-4f, -8.33333333e-3f);
    C = f2_add(f2_mulf(theta2, tail), Float2{0x1.5555560000000p-3f, -0x1.5555560000000p-28f});
  } else {
    C = f2_div(f2_sub({1.0f, 0.0f}, A), theta2);
  }
  const Float2 cross[9] = {{0.0f, 0.0f}, f2_neg(w[2]), w[1], w[2], {0.0f, 0.0f}, f2_neg(w[0]), f2_neg(w[1]), w[0], {0.0f, 0.0f}};
  UNROLL for (int i = 0; i < 9; ++i) {
    const int r = i / 3, col = i % 3;
    const Float2 ww = f2_mul(w[r], w[col]);
    const Float2 twice = (r == col) ? f2_sub(ww, theta2) : ww;
    const Float2 rt = f2_add(f2_mul(A, cross[i]), f2_mul(B, twice));
    const Float2 vt = f2_add(f2_mul(B, cross[i]), f2_mul(C, twice));
    R[i] = (r == col) ? f2_addf(rt, 1.0f) : rt;
    V[i] = (r == col) ? f2_addf(vt, 1.0f) : vt;
  }
}

FD void to_quat_f2(const Float2 (&w)[3], Float2 (&q)[4]) {
  const Float2 theta2 = f2_add(f2_add(f2_mul(w[0], w[0]), f2_mul(w[1], w[1])), f2_mul(w[2], w[2]));
  const Float2 half2 = f2_mulf(theta2, 0.25f);
  Float2 sig, c;
  if (half2.hi <= 0.6168f) {
    sig = f2_poly_S(half2);
    c = f2_poly_C(half2);
  } else {
    const Float2 h = f2_sqrt(half2);
    Float2 sh;
    f2_sincos(h, sh, c);
    sig = f2_div(sh, h);
  }
  q[0] = c;
  const Float2 half_sig = f2_mulf(sig, 0.5f);
  UNROLL for (int i = 0; i < 3; ++i) q[i + 1] = f2_mul(half_sig, w[i]);
}

// Blue's two-accumulator overflow-proof squared-norm step (zero divides, zero .f64).
struct BlueAcc {
  float big, sml;
};
FD void blue_add(BlueAcc& a, float v) {
  const float av = fabsf(v);
  if (av > 0x1p52f) {
    const float t = av * 0x1p-76f;
    a.big = mad(t, t, a.big);
  } else {
    a.sml = mad(av, av, a.sml);
  }
}
FD void blue_merge(BlueAcc& a, BlueAcc b) {
  a.big += b.big;
  a.sml += b.sml;
}
FD float blue_norm(BlueAcc a) {
  if (a.big > 0.0f) {
    const float s = a.sml * 0x1p-76f;
    return 0x1p76f * sqrtf(mad(s, 0x1p-76f, a.big));
  }
  return sqrtf(a.sml);
}

// 96-byte record per observation: j[2][9] (18 floats), q[2][3] (6 floats).
FD void fetch_rec(const float4* rec, int e, float (&a)[24]) {
  UNROLL for (int i = 0; i < 6; ++i) {
    const float4 w = rec[6 * Size(e) + i];
    a[4 * i] = w.x;
    a[4 * i + 1] = w.y;
    a[4 * i + 2] = w.z;
    a[4 * i + 3] = w.w;
  }
}

template <class P>
__global__ void run_k(P p) {
  extern __shared__ float ws[];
  p(int(blockIdx.x), int(threadIdx.x), ws);
}

}  // namespace rba
