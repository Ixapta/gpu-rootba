// Scene access, linearization, normal-equation and block-factorization kernels.
#pragma once

namespace rba {

// ---------------- Float2 State Projection & Residual ----------------

struct SceneDev {
  int N, loss;
  float delta;
  const Float2 *cam, *R, *pt, *px;
  const int *view, *owner;
};

struct ObsF2 {
  float x[3], s[2], sq, radial, focal, r[2], root;
  Float2 loss;
  bool bad;
};

FD ObsF2 project_obs_f2(const SceneDev& g, int e) {
  ObsF2 o;
  const int cidx = g.view[e], pidx = g.owner[e];
  const Float2* c = g.cam + 9 * Size(cidx);
  const Float2* R = g.R + 9 * Size(cidx);
  const Float2* p = g.pt + 3 * Size(pidx);
  Float2 x[3];
  UNROLL for (int i = 0; i < 3; ++i) {
    Float2 acc = f2_mul(R[3 * i], p[0]);
    acc = f2_add(acc, f2_mul(R[3 * i + 1], p[1]));
    acc = f2_add(acc, f2_mul(R[3 * i + 2], p[2]));
    x[i] = f2_add(acc, c[3 + i]);
    o.x[i] = x[i].hi + x[i].lo;
  }
  const Float2 focal = c[6];
  if (x[2].hi == 0.0f || !(focal.hi > 0.0f) || !is_finite_f32(x[2].hi)) {
    o.bad = true;
    o.loss = {0.0f, 0.0f};
    o.s[0] = o.s[1] = o.sq = o.radial = o.focal = o.r[0] = o.r[1] = 0.0f;
    o.root = 1.0f;
    return o;
  }
  const Float2 s0 = f2_div(f2_neg(x[0]), x[2]);
  const Float2 s1 = f2_div(f2_neg(x[1]), x[2]);
  const Float2 sq = f2_add(f2_mul(s0, s0), f2_mul(s1, s1));
  const Float2 rad = f2_addf(f2_mul(sq, f2_add(c[7], f2_mul(sq, c[8]))), 1.0f);
  const Float2 fr = f2_mul(focal, rad);
  const Float2 r0 = f2_sub(f2_mul(fr, s0), g.px[2 * Size(e)]);
  const Float2 r1 = f2_sub(f2_mul(fr, s1), g.px[2 * Size(e) + 1]);
  Float2 loss = f2_add(f2_mul(r0, r0), f2_mul(r1, r1));
  float root = 1.0f;
  const bool ok = is_finite_f32(r0.hi) && is_finite_f32(r1.hi) && is_finite_f32(loss.hi) && is_finite_f32(loss.lo);
  if (!ok) {
    o.bad = true;
    o.loss = {0.0f, 0.0f};
    o.s[0] = o.s[1] = o.sq = o.radial = o.focal = o.r[0] = o.r[1] = 0.0f;
    o.root = 1.0f;
    return o;
  }
  if (g.loss == RBA_LOSS_HUBER && loss.hi > g.delta * g.delta) {
    const Float2 nrm = f2_sqrt(loss);
    root = sqrtf(g.delta / nrm.hi);
    const Float2 d2 = two_prod(g.delta, g.delta);
    loss = f2_sub(f2_mulf(nrm, 2.0f * g.delta), d2);
  }
  o.s[0] = s0.hi + s0.lo;
  o.s[1] = s1.hi + s1.lo;
  o.sq = sq.hi + sq.lo;
  o.radial = rad.hi + rad.lo;
  o.focal = focal.hi + focal.lo;
  o.r[0] = r0.hi + r0.lo;
  o.r[1] = r1.hi + r1.lo;
  o.root = root;
  o.loss = loss;
  o.bad = !is_finite_f32(loss.hi) || !is_finite_f32(loss.lo);
  return o;
}

struct PrecomputeRotations {
  const Float2* cam;
  Float2* R_out;
  int C;
  FD void operator()(int block, int t, float*) const {
    const int c = block * int(blockDim.x) + t;
    if (c >= C) return;
    Float2 w[3], R[9];
    UNROLL for (int i = 0; i < 3; ++i) w[i] = cam[9 * Size(c) + i];
    so3_exp_f2(w, R);
    UNROLL for (int k = 0; k < 9; ++k) R_out[9 * Size(c) + k] = R[k];
  }
};

struct Linearize {
  SceneDev g;
  float4* rec;
  float *jl, *r;
  int* jac_masked;
  FD void operator()(int block, int t, float*) const {
    const int e = block * int(blockDim.x) + t;
    if (e >= g.N) return;
    const ObsF2 o = project_obs_f2(g, e);
    const int cidx = g.view[e];
    const Float2* c = g.cam + 9 * Size(cidx);
    const Float2* Rf = g.R + 9 * Size(cidx);
    float R[9];
    UNROLL for (int k = 0; k < 9; ++k) R[k] = Rf[k].hi + Rf[k].lo;
    const float k1 = c[7].hi + c[7].lo, k2 = c[8].hi + c[8].lo;
    const float f = o.focal * o.root;
    const float curve = 2.0f * mad(2.0f * k2, o.sq, k1);
    float jc_tmp[18], jl_tmp[6];
    bool valid = !o.bad;
    UNROLL for (int i = 0; i < 2; ++i) {
      float d[3];
      UNROLL for (int j = 0; j < 2; ++j) {
        d[j] = -f * mad(curve * o.s[i], o.s[j], i == j ? o.radial : 0.0f) / o.x[2];
      }
      d[2] = mad(d[0], o.s[0], d[1] * o.s[1]);
      UNROLL for (int j = 0; j < 3; ++j) {
        const int k = (j + 1) % 3, l = (j + 2) % 3;
        jc_tmp[9 * i + j] = o.x[k] * d[l] - o.x[l] * d[k];
        jc_tmp[9 * i + 3 + j] = d[j];
        jl_tmp[3 * i + j] = mad(d[0], R[j], mad(d[1], R[j + 3], d[2] * R[j + 6]));
      }
      const float a = f * o.sq * o.s[i];
      jc_tmp[9 * i + 6] = o.root * o.radial * o.s[i];
      jc_tmp[9 * i + 7] = a;
      jc_tmp[9 * i + 8] = a * o.sq;
    }
    UNROLL for (int k = 0; k < 18; ++k) {
      if (!is_finite_f32(jc_tmp[k]) || fabsf(jc_tmp[k]) > 1e18f) valid = false;
    }
    UNROLL for (int k = 0; k < 6; ++k) {
      if (!is_finite_f32(jl_tmp[k]) || fabsf(jl_tmp[k]) > 1e18f) valid = false;
    }
    float* out = reinterpret_cast<float*>(rec + 6 * Size(e));
    if (!valid) {
      atomicAdd(jac_masked, 1);
      UNROLL for (int k = 0; k < 18; ++k) out[k] = 0.0f;
      UNROLL for (int k = 0; k < 6; ++k) jl[Size(k) * Size(g.N) + e] = 0.0f;
      r[2 * Size(e)] = 0.0f;
      r[2 * Size(e) + 1] = 0.0f;
      return;
    }
    UNROLL for (int k = 0; k < 18; ++k) out[k] = jc_tmp[k];
    UNROLL for (int k = 0; k < 6; ++k) jl[Size(k) * Size(g.N) + e] = jl_tmp[k];
    r[2 * Size(e)] = o.root * o.r[0];
    r[2 * Size(e) + 1] = o.root * o.r[1];
  }
};

struct LossSum {
  SceneDev g;
  Float2* out;
  int* bad_count;
  FD void operator()(int block, int t, float*) const {
    const int w = block * int(blockDim.x / 32) + t / 32;
    const int lane = t % 32;
    const int first = w * kChunk;
    if (first >= g.N) return;
    Float2 s[1] = {{0.0f, 0.0f}};
    int local_bad = 0;
    for (int i = lane; i < kChunk && first + i < g.N; i += 32) {
      const ObsF2 o = project_obs_f2(g, first + i);
      if (o.bad) {
        ++local_bad;
      } else {
        add(s[0], f2_mulf(o.loss, 0.5f));
      }
    }
    warp_sum(s);
    UNROLL for (int o = 16; o > 0; o /= 2) local_bad += __shfl_xor_sync(~0u, local_bad, o);
    if (lane == 0) {
      out[w] = s[0];
      if (local_bad > 0) atomicAdd(bad_count, local_bad);
    }
  }
};

struct Dot2Chunks {
  const float *x, *y;
  int count;
  Float2* out;
  FD void operator()(int block, int t, float*) const {
    const int w = block * int(blockDim.x / 32) + t / 32;
    const int lane = t % 32;
    const int first = w * kChunk;
    if (first >= count) return;
    Float2 s[1] = {{0.0f, 0.0f}};
    for (int i = lane; i < kChunk && first + i < count; i += 32) {
      add(s[0], two_prod(x[first + i], y[first + i]));
    }
    warp_sum(s);
    if (lane == 0) out[w] = s[0];
  }
};

struct SumFloat2Chunks {
  const Float2* in;
  int count;
  Float2* out;
  FD void operator()(int block, int t, float*) const {
    const int w = block * int(blockDim.x / 32) + t / 32;
    const int lane = t % 32;
    const int first = w * kChunk;
    if (first >= count) return;
    Float2 s[1] = {{0.0f, 0.0f}};
    for (int i = lane; i < kChunk && first + i < count; i += 32) add(s[0], in[first + i]);
    warp_sum(s);
    if (lane == 0) out[w] = s[0];
  }
};

struct ReduceFloat2Final {
  const Float2* in;
  int count;
  Float2* out;
  FD void operator()(int, int t, float*) const {
    Float2 s[1] = {{0.0f, 0.0f}};
    for (int i = t; i < count; i += 32) add(s[0], in[i]);
    warp_sum(s);
    if (t == 0) *out = two_sum(s[0].hi, s[0].lo);
  }
};

struct ReduceMaxAbs {
  const float* in;
  int count;
  float* out;
  FD void operator()(int block, int t, float*) const {
    const int w = block * int(blockDim.x / 32) + t / 32;
    const int lane = t % 32;
    const int first = w * kChunk;
    if (first >= count) return;
    float hi = 0.0f;
    for (int i = lane; i < kChunk && first + i < count; i += 32) {
      const float v = fabsf(in[first + i]);
      hi = (v > hi || !is_finite_f32(v)) ? v : hi;
    }
    UNROLL for (int o = 16; o > 0; o /= 2) {
      const float other = shfl_xor(hi, o);
      hi = (other > hi || !is_finite_f32(other)) ? other : hi;
    }
    if (lane == 0) out[w] = hi;
  }
};

struct Csr {
  const int *offset, *slot;
};

struct CamChunkDesc {
  int cam, begin, count;
};

FD void chol_solve(const float* L, float (&v)[9]) {
  UNROLL for (int a = 0; a < 9; ++a) {
    UNROLL for (int b = 0; b < a; ++b) v[a] = mad(-L[tri(a, b)], v[b], v[a]);
    v[a] *= L[tri(a, a)];
  }
  UNROLL for (int a = 8; a >= 0; --a) {
    UNROLL for (int b = a + 1; b < 9; ++b) v[a] = mad(-L[tri(b, a)], v[b], v[a]);
    v[a] *= L[tri(a, a)];
  }
}

struct CameraNormals {
  Csr c;
  float4* rec;
  const float* r;
  float *gradient, *scale;
  FD void operator()(int cam, int t, float* ws) const {
    const int first = c.offset[cam], count = c.offset[cam + 1] - first;
    Float2 g[9];
    BlueAcc b[9];
    UNROLL for (int k = 0; k < 9; ++k) {
      g[k] = {0.0f, 0.0f};
      b[k] = {0.0f, 0.0f};
    }
    for (int i = t; i < count; i += int(blockDim.x)) {
      const int e = c.slot[first + i];
      const float* j = reinterpret_cast<const float*>(rec + 6 * Size(e));
      const float r0 = r[2 * Size(e)], r1 = r[2 * Size(e) + 1];
      UNROLL for (int k = 0; k < 9; ++k) {
        const float v0 = j[k], v1 = j[9 + k];
        add(g[k], two_prod(v0, r0));
        add(g[k], two_prod(v1, r1));
        blue_add(b[k], v0);
        blue_add(b[k], v1);
      }
    }
    warp_sum(g);
    UNROLL for (int o = 16; o > 0; o /= 2) {
      UNROLL for (int k = 0; k < 9; ++k) {
        b[k].big += shfl_xor(b[k].big, o);
        b[k].sml += shfl_xor(b[k].sml, o);
      }
    }
    if (t % 32 == 0) {
      const int w = t / 32;
      UNROLL for (int k = 0; k < 9; ++k) {
        ws[4 * (9 * w + k)] = g[k].hi;
        ws[4 * (9 * w + k) + 1] = g[k].lo;
        ws[4 * (9 * w + k) + 2] = b[k].big;
        ws[4 * (9 * w + k) + 3] = b[k].sml;
      }
    }
    __syncthreads();
    if (t == 0) {
      const int warps = int(blockDim.x / 32);
      for (int w = 1; w < warps; ++w) {
        UNROLL for (int k = 0; k < 9; ++k) {
          add(g[k], Float2{ws[4 * (9 * w + k)], ws[4 * (9 * w + k) + 1]});
          blue_merge(b[k], BlueAcc{ws[4 * (9 * w + k) + 2], ws[4 * (9 * w + k) + 3]});
        }
      }
      UNROLL for (int k = 0; k < 9; ++k) {
        gradient[9 * Size(cam) + k] = g[k].hi + g[k].lo;
        const float nrm = blue_norm(b[k]);
        ws[k] = scale[9 * Size(cam) + k] = (nrm > 0.0f && is_finite_f32(nrm)) ? (1.0f / nrm) : 1.0f;
      }
    }
    __syncthreads();
    for (int i = t; i < count; i += int(blockDim.x)) {
      float* j = reinterpret_cast<float*>(rec + 6 * Size(c.slot[first + i]));
      UNROLL for (int k = 0; k < 9; ++k) {
        const float sc = ws[k];
        j[k] *= sc;
        j[9 + k] *= sc;
      }
    }
  }
};

struct LandmarkNormals {
  int P, N;
  const int* offset;
  const float *jl, *r;
  float *gradient, *norm_out;
  FD void operator()(int block, int t, float*) const {
    const int p = block * int(blockDim.x) + t;
    if (p >= P) return;
    const int begin = offset[p], end = offset[p + 1];
    Float2 g[3] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    BlueAcc b[3] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    for (int e = begin; e < end; ++e) {
      const float r0 = r[2 * Size(e)], r1 = r[2 * Size(e) + 1];
      UNROLL for (int k = 0; k < 3; ++k) {
        const float v0 = jl[Size(k) * Size(N) + e];
        const float v1 = jl[Size(3 + k) * Size(N) + e];
        add(g[k], two_prod(v0, r0));
        add(g[k], two_prod(v1, r1));
        blue_add(b[k], v0);
        blue_add(b[k], v1);
      }
    }
    UNROLL for (int k = 0; k < 3; ++k) {
      gradient[3 * Size(p) + k] = g[k].hi + g[k].lo;
      const float nrm = blue_norm(b[k]);
      norm_out[3 * Size(p) + k] = (nrm > 0.0f && is_finite_f32(nrm)) ? nrm : 1.0f;
    }
  }
};

template <bool Schur>
struct CameraBlocks {
  Csr c;
  const float4* rec;
  float* H;
  FD void operator()(int cam, int t, float* ws) const {
    const int first = c.offset[cam], count = c.offset[cam + 1] - first;
    float s[45] = {};
    for (int i = t; i < count; i += int(blockDim.x)) {
      float a[24];
      fetch_rec(rec, c.slot[first + i], a);
      float g00 = 1.0f, g01 = 0.0f, g11 = 1.0f;
      if constexpr (Schur) {
        // Form 2x2 core (I2 - Q1_e Q1_e^T) in Float2 to eliminate cancellation
        Float2 f00{1.0f, 0.0f}, f01{0.0f, 0.0f}, f11{1.0f, 0.0f};
        UNROLL for (int k = 0; k < 3; ++k) {
          add(f00, f2_neg(two_prod(a[18 + k], a[18 + k])));
          add(f01, f2_neg(two_prod(a[18 + k], a[21 + k])));
          add(f11, f2_neg(two_prod(a[21 + k], a[21 + k])));
        }
        g00 = f00.hi + f00.lo;
        g01 = f01.hi + f01.lo;
        g11 = f11.hi + f11.lo;
        g00 = g00 > 0.0f ? g00 : 0.0f;
        g11 = g11 > 0.0f ? g11 : 0.0f;
      }
      UNROLL for (int p = 0; p < 9; ++p) {
        const float u = mad(g00, a[p], g01 * a[9 + p]);
        const float v = mad(g01, a[p], g11 * a[9 + p]);
        UNROLL for (int q = 0; q <= p; ++q) s[tri(p, q)] = mad(u, a[q], mad(v, a[9 + q], s[tri(p, q)]));
      }
    }
    warp_sum(s);
    if (t % 32 == 0) {
      const int w = t / 32;
      UNROLL for (int k = 0; k < 45; ++k) ws[45 * w + k] = s[k];
    }
    __syncthreads();
    if (t >= 45) return;
    float v = 0.0f;
    const int warps = int(blockDim.x / 32);
    for (int w = 0; w < warps; ++w) v += ws[45 * w + t];
    H[45 * Size(cam) + t] = v;
  }
};

struct FactorCameras {
  const float* H;
  float damping;
  float* L;
  int C;
  FD void operator()(int block, int t, float*) const {
    const int cam = block * int(blockDim.x) + t;
    if (cam >= C) return;
    float shift = damping;
    float l[45];
    bool ok = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
      UNROLL for (int k = 0; k < 45; ++k) l[k] = H[45 * Size(cam) + k];
      ok = true;
      UNROLL for (int a = 0; a < 9; ++a) {
        const float diag0 = H[45 * Size(cam) + tri(a, a)] + shift;
        const float floor_piv = (1e-6f * diag0 > 1e-7f) ? (1e-6f * diag0) : 1e-7f;
        UNROLL for (int b = 0; b <= a; ++b) {
          float v = l[tri(a, b)] + (a == b ? shift : 0.0f);
          UNROLL for (int k = 0; k < b; ++k) v = mad(-l[tri(a, k)], l[tri(b, k)], v);
          if (a == b) {
            if (!(v >= floor_piv)) {
              ok = false;
              v = floor_piv;
            }
            l[tri(a, b)] = 1.0f / sqrtf(v);
          } else {
            l[tri(a, b)] = v * l[tri(b, b)];
          }
        }
      }
      if (ok) break;
      shift = shift * 4.0f + 1e-5f;
    }
    if (!ok) {
      // Diagonal fallback if block is still poorly conditioned
      UNROLL for (int a = 0; a < 9; ++a) {
        UNROLL for (int b = 0; b <= a; ++b) {
          if (a == b) {
            const float d = H[45 * Size(cam) + tri(a, a)] + damping;
            l[tri(a, a)] = 1.0f / sqrtf(d > 1e-7f ? d : 1e-7f);
          } else {
            l[tri(a, b)] = 0.0f;
          }
        }
      }
    }
    UNROLL for (int k = 0; k < 45; ++k) L[45 * Size(cam) + k] = l[k];
  }
};

template <int Team>
struct FactorLandmarks {
  int first_point, last_point, max_rows, N, scratch_obs_base;
  const int* offset;
  const float *jl, *r, *norm_in;
  float damping;
  float4* rec;
  float *scratch, *upper;
  float4* u0;
  Float2* energy;

  FD float dot_col(const float* a, const float* b, int rows, int lane) const {
    float s[1] = {0.0f};
    constexpr int step = (Team == 1) ? 32 : 1;
    for (int i = lane; i < rows; i += Team) s[0] = mad(a[i * step], b[i * step], s[0]);
    if constexpr (Team == 32) warp_sum(s);
    return s[0];
  }

  FD void operator()(int block, int t, float* ws) const {
    const int lane = (Team == 1) ? 0 : (t % 32);
    const int p = first_point + ((Team == 1) ? (block * int(blockDim.x) + t) : (block * int(blockDim.x / 32) + t / 32));
    if (p >= last_point) return;
    const int begin = offset[p], n = offset[p + 1] - begin;
    if (n == 0) {
      if (lane == 0) {
        float* R = upper + 6 * Size(p);
        R[0] = 1.0f; R[1] = 0.0f; R[2] = 0.0f; R[3] = 1.0f; R[4] = 0.0f; R[5] = 1.0f;
        u0[p] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        energy[p] = {0.0f, 0.0f};
      }
      return;
    }
    const int rows = 2 * n + 3, height = max_rows + 3;
    constexpr int step = (Team == 1) ? 32 : 1;
    float* base = (Team == 1)
                      ? (ws + 96 * height * (t / 32) + (t % 32))
                      : (scratch + 3 * (2 * Size(begin - scratch_obs_base) + 3 * Size(p - first_point)));
    const int stride = (Team == 1) ? (32 * height) : rows;
    float *q0 = base, *q1 = base + stride, *q2 = base + 2 * stride;

    const float inv0 = 1.0f / norm_in[3 * Size(p)];
    const float inv1 = 1.0f / norm_in[3 * Size(p) + 1];
    const float inv2 = 1.0f / norm_in[3 * Size(p) + 2];
    const float sq_lam = sqrtf(damping);

    for (int i = lane; i < rows; i += Team) {
      const int e = begin + i / 2, d = i & 1;
      const bool own = i < 2 * n;
      const float* row = jl + Size(own ? e : 0) + (d ? 3 * Size(N) : 0);
      q0[i * step] = own ? (row[0] * inv0) : (i == 2 * n ? sq_lam : 0.0f);
      q1[i * step] = own ? (row[Size(N)] * inv1) : (i == 2 * n + 1 ? sq_lam : 0.0f);
      q2[i * step] = own ? (row[2 * Size(N)] * inv2) : (i == 2 * n + 2 ? sq_lam : 0.0f);
    }
    if constexpr (Team == 32) __syncwarp();

    auto unit = [&](float* q) {
      const float s = sqrtf(dot_col(q, q, rows, lane));
      const float g = (s > 0.0f) ? (1.0f / s) : 0.0f;
      for (int i = lane; i < rows; i += Team) q[i * step] *= g;
      if constexpr (Team == 32) __syncwarp();
      return s;
    };
    auto strip = [&](const float* b, float* q) {
      const float s = dot_col(b, q, rows, lane);
      for (int i = lane; i < rows; i += Team) q[i * step] = mad(-s, b[i * step], q[i * step]);
      if constexpr (Team == 32) __syncwarp();
      return s;
    };

    const float r00 = unit(q0);
    float r01 = strip(q0, q1);
    r01 += strip(q0, q1);
    const float r11 = unit(q1);
    float r02 = strip(q0, q2), r12 = strip(q1, q2);
    r02 += strip(q0, q2);
    r12 += strip(q1, q2);
    const float r22 = unit(q2);

    Float2 u[3] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    for (int i = lane; i < 2 * n; i += Team) {
      const float y = r[2 * Size(begin) + i];
      float* q = reinterpret_cast<float*>(rec + 6 * Size(begin + i / 2)) + 18 + 3 * (i & 1);
      const float v0 = q0[i * step], v1 = q1[i * step], v2 = q2[i * step];
      q[0] = v0;
      q[1] = v1;
      q[2] = v2;
      add(u[0], two_prod(v0, y));
      add(u[1], two_prod(v1, y));
      add(u[2], two_prod(v2, y));
    }
    if constexpr (Team == 32) warp_sum(u);
    if (lane != 0) return;
    float* R = upper + 6 * Size(p);
    R[0] = r00; R[1] = r01; R[2] = r02; R[3] = r11; R[4] = r12; R[5] = r22;
    const float u0x = u[0].hi + u[0].lo, u0y = u[1].hi + u[1].lo, u0z = u[2].hi + u[2].lo;
    u0[p] = make_float4(u0x, u0y, u0z, 0.0f);
    Float2 g{0.0f, 0.0f};
    add(g, two_prod(u0x, u0x));
    add(g, two_prod(u0y, u0y));
    add(g, two_prod(u0z, u0z));
    energy[p] = g;
  }
};

}  // namespace rba
