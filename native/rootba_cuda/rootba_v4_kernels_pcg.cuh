// Schur operator, PCG, back-substitution and retraction kernels.
#pragma once

namespace rba {

// ---------------- Hybrid Explicit Dense Schur S Kernels (C <= 512, 0 stack, 0 atomics) ----------------

// Precompute Y_e = Jc_e^T * Q1_e (9x3 = 27 floats, padded to 32 floats = 128 B cache line per obs)
struct BuildY {
  int N;
  const float4* rec;
  float* Y;  // [N * 32], layout: Y[32*e + 3*i + k] for row i in 0..8, col k in 0..2
  FD void operator()(int block, int t, float*) const {
    const int e = block * int(blockDim.x) + t;
    if (e >= N) return;
    float a[24];
    fetch_rec(rec, e, a);
    float* dst = Y + 32 * Size(e);
    UNROLL for (int i = 0; i < 9; ++i) {
      const float j0 = a[i], j1 = a[9 + i];
      UNROLL for (int k = 0; k < 3; ++k) {
        dst[3 * i + k] = mad(j0, a[18 + k], j1 * a[21 + k]);
      }
    }
  }
};

// Assemble off-diagonal 9x9 blocks S_{c1, c2} = -sum_k Y_{e_k} * Y_{f_k}^T (c1 < c2).
// 1 warp per non-empty block (4 warps/CTA = 128 thr/blk). lane = 9*s + i (s in 0..2, i in 0..8).
// Only 18 accumulator registers per lane -> 0 stack, 0 spills, 0 atomics, 100% deterministic!
struct AssembleOffDiagS {
  int B, n;
  const int *block_c1, *block_c2, *pair_off, *pair_e, *pair_f;
  const float* Y;
  float* S;  // [n * n]
  FD void operator()(int block, int t, float*) const {
    const int bid = block * int(blockDim.x / 32) + t / 32;
    if (bid >= B) return;
    const int lane = t % 32;
    const int s = lane / 9;
    const int i = lane - 9 * s;  // 0..8 for lanes 0..26
    const int off0 = pair_off[bid], off1 = pair_off[bid + 1];
    Float2 acc[9];
    UNROLL for (int j = 0; j < 9; ++j) acc[j] = {0.0f, 0.0f};
    if (lane < 27) {
      for (int k = off0 + s; k < off1; k += 3) {
        const float* ye = Y + 32 * Size(pair_e[k]) + 3 * i;
        const float* yf = Y + 32 * Size(pair_f[k]);
        const float ye0 = ye[0], ye1 = ye[1], ye2 = ye[2];
        UNROLL for (int j = 0; j < 9; ++j) {
          const float dot = mad(ye0, yf[3 * j], mad(ye1, yf[3 * j + 1], ye2 * yf[3 * j + 2]));
          add(acc[j], Float2{dot, 0.0f});
        }
      }
    }
    // Deterministic merge of s=0, 1, 2 into lanes 0..8
    UNROLL for (int j = 0; j < 9; ++j) {
      const Float2 p1 = {__shfl_down_sync(~0u, acc[j].hi, 9), __shfl_down_sync(~0u, acc[j].lo, 9)};
      const Float2 p2 = {__shfl_down_sync(~0u, acc[j].hi, 18), __shfl_down_sync(~0u, acc[j].lo, 18)};
      if (lane < 9) {
        add(acc[j], p1);
        add(acc[j], p2);
      }
    }
    if (lane < 9) {
      const int r0 = 9 * block_c1[bid] + i;
      const int c0 = 9 * block_c2[bid];
      UNROLL for (int j = 0; j < 9; ++j) {
        const float val = -(acc[j].hi + acc[j].lo);
        S[Size(r0) * Size(n) + (c0 + j)] = val;
        S[Size(c0 + j) * Size(n) + r0] = val;
      }
    }
  }
};

struct WriteDiagS {
  int C, n;
  const float* H_sj;
  float damping;
  float* S;
  FD void operator()(int block, int t, float*) const {
    const int c = block * int(blockDim.x) + t;
    if (c >= C) return;
    const float* H = H_sj + 45 * Size(c);
    const int base = 9 * c;
    UNROLL for (int a = 0; a < 9; ++a) {
      UNROLL for (int b = 0; b <= a; ++b) {
        const float v = H[tri(a, b)] + (a == b ? damping : 0.0f);
        S[Size(base + a) * Size(n) + (base + b)] = v;
        if (a != b) S[Size(base + b) * Size(n) + (base + a)] = v;
      }
    }
  }
};

struct Scalars {
  float alpha, beta, rz, model, r0_norm2;
  int done, iterations, nash_streak, breakdown;
};

// Dense GEMV y = S * p and partial curvature p[row] * y[row]. 1 warp per row (4 warps/block).
struct DenseGemvSchur {
  int n;
  const float *S, *p;
  float* out;
  Float2* curv_partial;
  const Scalars* k_guard;
  FD void operator()(int block, int t, float*) const {
    if (k_guard && k_guard->done) return;
    const int row = block * int(blockDim.x / 32) + t / 32;
    if (row >= n) return;
    const int lane = t % 32;
    const float* srow = S + Size(row) * Size(n);
    Float2 acc[1] = {{0.0f, 0.0f}};
    for (int j = lane; j < n; j += 32) {
      add(acc[0], two_prod(srow[j], p[j]));
    }
    warp_sum(acc);
    if (lane == 0) {
      const float y = acc[0].hi + acc[0].lo;
      out[row] = y;
      curv_partial[row] = two_prod(p[row], y);
    }
  }
};

// ---------------- Implicit Matrix-Free Schur / Power-Series Kernels ----------------

template <int Team>
struct LandmarkReduce {
  int first_point, last_point;
  const int *offset, *view;
  const float4* rec;
  const float* x;
  float4* u;
  const Scalars* k_guard;
  FD void operator()(int block, int t, float*) const {
    if (k_guard && k_guard->done) return;
    const int lane = (Team == 1) ? 0 : (t % 32);
    const int p = first_point + ((Team == 1) ? (block * int(blockDim.x) + t) : (block * int(blockDim.x / 32) + t / 32));
    if (p >= last_point) return;
    Float2 s[3] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    for (int e = offset[p] + lane; e < offset[p + 1]; e += Team) {
      float a[24];
      fetch_rec(rec, e, a);
      const float* v = x + 9 * Size(view[e]);
      float y0 = 0.0f, y1 = 0.0f;
      UNROLL for (int k = 0; k < 9; ++k) {
        const float w = v[k];
        y0 = mad(a[k], w, y0);
        y1 = mad(a[9 + k], w, y1);
      }
      UNROLL for (int k = 0; k < 3; ++k) {
        add(s[k], two_prod(a[18 + k], y0));
        add(s[k], two_prod(a[21 + k], y1));
      }
    }
    if constexpr (Team == 32) warp_sum(s);
    if (lane == 0) u[p] = make_float4(s[0].hi + s[0].lo, s[1].hi + s[1].lo, s[2].hi + s[2].lo, 0.0f);
  }
};

enum GatherMode { MODE_SCHUR, MODE_RHS, MODE_POWER };

template <GatherMode M>
struct CameraGatherChunk {
  const CamChunkDesc* chunks;
  const int *cam_slot, *owner;
  const float4 *rec, *u;
  const float *x, *r;
  Float2* chunk_out;
  const Scalars* k_guard;

  FD void operator()(int cid, int t, float* ws) const {
    if (k_guard && k_guard->done) return;
    const CamChunkDesc desc = chunks[cid];
    const int cam = desc.cam, first = desc.begin, count = desc.count;
    float v[9];
    if constexpr (M == MODE_SCHUR) {
      UNROLL for (int k = 0; k < 9; ++k) v[k] = x[9 * Size(cam) + k];
    }
    float acc[10] = {};
    for (int i = t; i < count; i += int(blockDim.x)) {
      const int e = cam_slot[first + i];
      float a[24];
      fetch_rec(rec, e, a);
      const float4 w = u[owner[e]];
      const float g0 = mad(a[18], w.x, mad(a[19], w.y, a[20] * w.z));
      const float g1 = mad(a[21], w.x, mad(a[22], w.y, a[23] * w.z));
      float y0 = 0.0f, y1 = 0.0f;
      if constexpr (M == MODE_SCHUR) {
        UNROLL for (int k = 0; k < 9; ++k) {
          y0 = mad(a[k], v[k], y0);
          y1 = mad(a[9 + k], v[k], y1);
        }
      }
      if constexpr (M == MODE_RHS) {
        y0 = r[2 * Size(e)];
        y1 = r[2 * Size(e) + 1];
      }
      const float z0 = (M == MODE_POWER) ? g0 : (y0 - g0);
      const float z1 = (M == MODE_POWER) ? g1 : (y1 - g1);
      UNROLL for (int k = 0; k < 9; ++k) acc[k] = mad(a[k], z0, mad(a[9 + k], z1, acc[k]));
      if constexpr (M == MODE_SCHUR) acc[9] = mad(y0, z0, mad(y1, z1, acc[9]));
    }
    Float2 s[10];
    UNROLL for (int k = 0; k < 10; ++k) s[k] = {acc[k], 0.0f};
    warp_sum(s);
    if (t % 32 == 0) {
      const int w = t / 32;
      UNROLL for (int k = 0; k < 10; ++k) {
        ws[2 * (10 * w + k)] = s[k].hi;
        ws[2 * (10 * w + k) + 1] = s[k].lo;
      }
    }
    __syncthreads();
    if (t != 0) return;
    const int warps = int(blockDim.x / 32);
    for (int w = 1; w < warps; ++w) {
      UNROLL for (int k = 0; k < 10; ++k) add(s[k], Float2{ws[2 * (10 * w + k)], ws[2 * (10 * w + k) + 1]});
    }
    Float2* dst = chunk_out + 10 * Size(cid);
    UNROLL for (int k = 0; k < 10; ++k) dst[k] = s[k];
  }
};

template <GatherMode M>
struct CameraFinalize {
  int C;
  const int* cam_chunk_off;
  const Float2* chunk_out;
  const float *x, *r, *L;
  float damping;
  float *out, *z;
  Float2* partial;
  const Scalars* k_guard;

  FD void operator()(int block, int t, float*) const {
    if (k_guard && k_guard->done) return;
    const int cam = block * int(blockDim.x) + t;
    if (cam >= C) return;
    const int c0 = cam_chunk_off[cam], c1 = cam_chunk_off[cam + 1];
    Float2 s[10];
    UNROLL for (int k = 0; k < 10; ++k) s[k] = {0.0f, 0.0f};
    for (int cid = c0; cid < c1; ++cid) {
      const Float2* src = chunk_out + 10 * Size(cid);
      UNROLL for (int k = 0; k < 10; ++k) add(s[k], src[k]);
    }
    float o[9];
    UNROLL for (int k = 0; k < 9; ++k) {
      if constexpr (M == MODE_SCHUR) {
        const float vk = x[9 * Size(cam) + k];
        add(s[k], two_prod(damping, vk));
        add(s[9], two_prod(damping * vk, vk));
      }
      if constexpr (M == MODE_POWER) add(s[k], Float2{r[9 * Size(cam) + k], 0.0f});
      o[k] = (M == MODE_RHS) ? -(s[k].hi + s[k].lo) : (s[k].hi + s[k].lo);
      if constexpr (M != MODE_POWER) out[9 * Size(cam) + k] = o[k];
    }
    if constexpr (M == MODE_SCHUR) {
      partial[cam] = s[9];
      return;
    }
    if constexpr (M == MODE_RHS) {
      Float2 rr{0.0f, 0.0f};
      UNROLL for (int k = 0; k < 9; ++k) add(rr, two_prod(o[k], o[k]));
      partial[2 * Size(cam) + 1] = rr;
    }
    chol_solve(L + 45 * Size(cam), o);
    Float2 g{0.0f, 0.0f};
    UNROLL for (int k = 0; k < 9; ++k) {
      z[9 * Size(cam) + k] = o[k];
      add(g, two_prod(o[k], (M == MODE_RHS) ? out[9 * Size(cam) + k] : r[9 * Size(cam) + k]));
    }
    if constexpr (M == MODE_RHS) {
      partial[2 * Size(cam)] = g;
    } else {
      partial[cam] = g;
    }
  }
};

// ---------------- PCG Control, Backsub & Float2 Retraction ----------------

struct PcgInitScalars {
  const Float2* partial;
  const Float2* rz_override;
  int C;
  Scalars* k;
  Scalars* host;
  FD void operator()(int, int t, float*) const {
    Float2 s[2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (int c = t; c < C; c += 32) {
      add(s[0], rz_override ? rz_override[c] : partial[2 * Size(c)]);
      add(s[1], partial[2 * Size(c) + 1]);
    }
    warp_sum(s);
    if (t != 0) return;
    const float rz = s[0].hi + s[0].lo;
    const float r0 = s[1].hi + s[1].lo;
    k->alpha = 0.0f;
    k->beta = 0.0f;
    k->rz = rz;
    k->model = 0.0f;
    k->r0_norm2 = r0;
    k->done = !(rz > 0.0f && r0 > 0.0f);
    k->iterations = 0;
    k->nash_streak = 0;
    k->breakdown = 0;
    *host = *k;
  }
};

struct PcgSetAlpha {
  const Float2* curv_partial;
  int count;
  Scalars* k;
  FD void operator()(int, int t, float*) const {
    if (k->done) return;
    Float2 s[1] = {{0.0f, 0.0f}};
    for (int i = t; i < count; i += 32) add(s[0], curv_partial[i]);
    warp_sum(s);
    if (t != 0) return;
    const float curved = s[0].hi + s[0].lo;
    if (!(curved > 0.0f) || !is_finite_f32(curved)) {
      k->alpha = 0.0f;
      k->done = 1;
      k->breakdown = 1;
    } else {
      k->alpha = k->rz / curved;
    }
  }
};

struct PcgUpdateXRZ {
  const Scalars* k;
  const float *p, *image, *L;
  float *x, *r, *z;
  Float2* partial;
  int C;
  FD void operator()(int block, int t, float*) const {
    if (k->done) return;
    const int cam = block * int(blockDim.x) + t;
    if (cam >= C) return;
    const float a = k->alpha;
    float v[9];
    Float2 rr{0.0f, 0.0f}, rz{0.0f, 0.0f}, old{0.0f, 0.0f};
    UNROLL for (int i = 0; i < 9; ++i) {
      const Size at = 9 * Size(cam) + i;
      x[at] = mad(a, p[at], x[at]);
      v[i] = r[at] = mad(-a, image[at], r[at]);
      add(rr, two_prod(v[i], v[i]));
      add(old, two_prod(v[i], z[at]));
    }
    float w[9];
    UNROLL for (int i = 0; i < 9; ++i) w[i] = v[i];
    chol_solve(L + 45 * Size(cam), w);
    UNROLL for (int i = 0; i < 9; ++i) {
      z[9 * Size(cam) + i] = w[i];
      add(rz, two_prod(w[i], v[i]));
    }
    partial[3 * Size(cam)] = rr;
    partial[3 * Size(cam) + 1] = rz;
    partial[3 * Size(cam) + 2] = old;
  }
};

struct PcgFinishIter {
  const Float2* partial3;
  const Float2* rz_override;
  int C;
  float tol2, eta, restart;
  int max_iters;
  Scalars* k;
  Scalars* host;
  int write_host;
  FD void operator()(int, int t, float*) const {
    if (k->done) {
      if (t == 0 && write_host) *host = *k;
      return;
    }
    Float2 s[3] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    for (int c = t; c < C; c += 32) {
      add(s[0], partial3[3 * Size(c)]);
      add(s[1], rz_override ? rz_override[c] : partial3[3 * Size(c) + 1]);
      add(s[2], partial3[3 * Size(c) + 2]);
    }
    warp_sum(s);
    if (t != 0) return;
    const float rr = s[0].hi + s[0].lo;
    const float rz = s[1].hi + s[1].lo;
    const float mixed = fabsf(s[2].hi + s[2].lo);
    const float gain = k->alpha * k->rz;
    const float model = k->model + gain;
    const int n = k->iterations + 1;
    k->model = model;
    k->iterations = n;
    k->beta = (mixed > restart * rz) ? 0.0f : (rz / k->rz);
    k->rz = rz;
    const bool tol_hit = (rr <= tol2 * k->r0_norm2);
    const bool nash_now = (eta > 0.0f && n >= 10 && float(n) * gain <= eta * model);
    const int streak = nash_now ? (k->nash_streak + 1) : 0;
    k->nash_streak = streak;
    k->done = !(rz > 0.0f) || !is_finite_f32(rz) || tol_hit || (streak >= 2) || (n >= max_iters);
    if (write_host) *host = *k;
  }
};

struct PcgUpdateP {
  const Scalars* k;
  const float* z;
  float* p;
  int size;
  FD void operator()(int block, int t, float*) const {
    if (k->done) return;
    const int i = block * int(blockDim.x) + t;
    if (i >= size) return;
    p[i] = mad(k->beta, p[i], z[i]);
  }
};

struct PcgInitXP {
  const float* z;
  float *x, *p;
  int size;
  FD void operator()(int block, int t, float*) const {
    const int i = block * int(blockDim.x) + t;
    if (i >= size) return;
    x[i] = 0.0f;
    p[i] = z[i];
  }
};

struct CopyVec {
  const float* src;
  float* dst;
  int size;
  FD void operator()(int block, int t, float*) const {
    const int i = block * int(blockDim.x) + t;
    if (i >= size) return;
    dst[i] = src[i];
  }
};

struct SubVecNorm2 {
  const float *a, *b;
  int size;
  Float2* out;
  FD void operator()(int block, int t, float*) const {
    const int w = block * int(blockDim.x / 32) + t / 32;
    const int lane = t % 32;
    const int first = w * kChunk;
    if (first >= size) return;
    Float2 s[1] = {{0.0f, 0.0f}};
    for (int i = lane; i < kChunk && first + i < size; i += 32) {
      const float d = a[first + i] - b[first + i];
      add(s[0], two_prod(d, d));
    }
    warp_sum(s);
    if (lane == 0) out[w] = s[0];
  }
};

struct Backsub {
  int P;
  const int* offset;
  const float *upper, *norm_in;
  const Float2* pt;
  const float4 *u0, *u;
  Float2* out;
  Float2* energy;
  FD void operator()(int block, int t, float*) const {
    const int p = block * int(blockDim.x) + t;
    if (p >= P) return;
    if (offset[p] == offset[p + 1]) {
      UNROLL for (int k = 0; k < 3; ++k) out[3 * Size(p) + k] = pt[3 * Size(p) + k];
      energy[p] = {0.0f, 0.0f};
      return;
    }
    const float* R = upper + 6 * Size(p);
    const float4 a = u0[p], w = u[p];
    float ds[3];
    ds[2] = -(a.z + w.z) / R[5];
    ds[1] = (-(a.y + w.y) - R[4] * ds[2]) / R[3];
    ds[0] = (-(a.x + w.x) - R[1] * ds[1] - R[2] * ds[2]) / R[0];
    Float2 g{0.0f, 0.0f};
    UNROLL for (int k = 0; k < 3; ++k) {
      const float d = ds[k] / norm_in[3 * Size(p) + k];
      out[3 * Size(p) + k] = f2_addf(pt[3 * Size(p) + k], is_finite_f32(d) ? d : 0.0f);
      add(g, two_prod(ds[k], ds[k]));
    }
    energy[p] = g;
  }
};

// Full Float2 camera retraction: exp([d_w, d_v]) * [R_old | t_old], plus Float2 intrinsics & R rebuild.
struct RetractCameras {
  const Float2* cam;
  const float *scale, *step;
  Float2 *out, *rot;
  int C;
  FD void operator()(int block, int t, float*) const {
    const int id = block * int(blockDim.x) + t;
    if (id >= C) return;
    Float2 o[9], n[9], mw[3], mv[3], R[9], V[9], a[4], b[4], q[4];
    UNROLL for (int k = 0; k < 9; ++k) o[k] = cam[9 * Size(id) + k];
    UNROLL for (int k = 0; k < 3; ++k) {
      mw[k] = two_prod(scale[9 * Size(id) + k], step[9 * Size(id) + k]);
      mv[k] = two_prod(scale[9 * Size(id) + 3 + k], step[9 * Size(id) + 3 + k]);
      const Float2 dm = two_prod(scale[9 * Size(id) + 6 + k], step[9 * Size(id) + 6 + k]);
      n[6 + k] = f2_add(o[6 + k], dm);
    }
    se3_exp_f2(mw, R, V);
    UNROLL for (int i = 0; i < 3; ++i) {
      Float2 rt = f2_add(f2_add(f2_mul(R[3 * i], o[3]), f2_mul(R[3 * i + 1], o[4])), f2_mul(R[3 * i + 2], o[5]));
      Float2 vt = f2_add(f2_add(f2_mul(V[3 * i], mv[0]), f2_mul(V[3 * i + 1], mv[1])), f2_mul(V[3 * i + 2], mv[2]));
      n[3 + i] = f2_add(rt, vt);
    }
    Float2 ow[3] = {o[0], o[1], o[2]};
    to_quat_f2(mw, a);
    to_quat_f2(ow, b);
    q[0] = f2_sub(f2_mul(a[0], b[0]), f2_add(f2_add(f2_mul(a[1], b[1]), f2_mul(a[2], b[2])), f2_mul(a[3], b[3])));
    UNROLL for (int i = 1; i < 4; ++i) {
      const int j = i % 3 + 1, k = j % 3 + 1;
      q[i] = f2_add(f2_add(f2_mul(a[0], b[i]), f2_mul(b[0], a[i])), f2_sub(f2_mul(a[j], b[k]), f2_mul(a[k], b[j])));
    }
    const Float2 s2 = f2_add(f2_add(f2_mul(q[1], q[1]), f2_mul(q[2], q[2])), f2_mul(q[3], q[3]));
    const Float2 sn = f2_sqrt(s2);
    const bool neg = (q[0].hi < 0.0f);
    const Float2 q0_abs = neg ? f2_neg(q[0]) : q[0];
    Float2 gain;
    if (sn.hi > 1e-7f) {
      gain = f2_div(f2_mulf(f2_atan2(sn, q0_abs), 2.0f), sn);
    } else {
      gain = {2.0f, 0.0f};
    }
    if (neg) gain = f2_neg(gain);
    Float2 nw[3];
    UNROLL for (int i = 0; i < 3; ++i) nw[i] = n[i] = f2_mul(gain, q[i + 1]);
    so3_exp_f2(nw, R);
    UNROLL for (int k = 0; k < 9; ++k) {
      out[9 * Size(id) + k] = n[k];
      rot[9 * Size(id) + k] = R[k];
    }
  }
};

struct FactorSingleMatrix {
  const float* jacobian;
  float* q;
  int rows;
  FD float dot_col(const float* a, const float* b, int lane) const {
    float s[1] = {0.0f};
    for (int i = lane; i < rows; i += 32) s[0] = mad(a[i], b[i], s[0]);
    warp_sum(s);
    return s[0];
  }
  FD void operator()(int, int t, float*) const {
    float *q0 = q, *q1 = q + Size(rows), *q2 = q + 2 * Size(rows);
    for (int i = t; i < rows; i += 32) {
      q0[i] = jacobian[3 * Size(i)];
      q1[i] = jacobian[3 * Size(i) + 1];
      q2[i] = jacobian[3 * Size(i) + 2];
    }
    __syncwarp();
    auto unit = [&](float* c) {
      const float s = sqrtf(dot_col(c, c, t));
      const float g = (s > 0.0f) ? (1.0f / s) : 0.0f;
      for (int i = t; i < rows; i += 32) c[i] *= g;
      __syncwarp();
    };
    auto strip = [&](const float* b, float* c) {
      const float s = dot_col(b, c, t);
      for (int i = t; i < rows; i += 32) c[i] = mad(-s, b[i], c[i]);
      __syncwarp();
    };
    unit(q0);
    strip(q0, q1);
    strip(q0, q1);
    unit(q1);
    strip(q0, q2);
    strip(q1, q2);
    strip(q0, q2);
    strip(q1, q2);
    unit(q2);
  }
};

struct ProjectColumns {
  const float *q, *attached;
  float* out;
  int rows, columns;
  FD void operator()(int col, int t, float*) const {
    for (int i = t; i < rows; i += 32) out[Size(columns) * i + col] = attached[Size(columns) * i + col];
    for (int pass = 0; pass < 2; ++pass) {
      __syncwarp();
      Float2 u[3] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
      for (int i = t; i < rows; i += 32) {
        const float y = out[Size(columns) * i + col];
        UNROLL for (int k = 0; k < 3; ++k) add(u[k], two_prod(q[Size(k) * Size(rows) + i], y));
      }
      warp_sum(u);
      const float u0 = u[0].hi + u[0].lo, u1 = u[1].hi + u[1].lo, u2 = u[2].hi + u[2].lo;
      for (int i = t; i < rows; i += 32) {
        float v = out[Size(columns) * i + col];
        v = mad(-q[i], u0, v);
        v = mad(-q[Size(rows) + i], u1, v);
        v = mad(-q[2 * Size(rows) + i], u2, v);
        out[Size(columns) * i + col] = v;
      }
    }
  }
};

}  // namespace rba
