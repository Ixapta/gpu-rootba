// FP32 core of both backends. A team of 32 lanes is one warp on a GPU; the host emulates its summation
// order. No Jacobian or Schur complement is stored: every operator application rebuilds the blocks.
#pragma once

#include <cmath>
#include <cstddef>

#include "rootba_abi.h"

#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

namespace rba {

using Size = std::size_t;

constexpr int kLanes = 32;
constexpr int kLink = 18;         // merge transform of a QR block
constexpr int kBlockFloats = 17;  // per row: Jc(9), Jl(3), Q(3), y, z
constexpr int kChunk = 1024;      // elements per team in flat loops

struct Float2 {
  float hi, lo;
};

HD Float2 two_sum(float a, float b) {
  const float sum = a + b, shifted = sum - a;
  return {sum, (a - (sum - shifted)) + (b - shifted)};
}

HD Float2 two_prod(float a, float b) {
  const float product = a * b;
  return {product, std::fma(a, b, -product)};
}

HD void add(float& sum, float value) { sum += value; }

// Dot2 step of Ogita, Rump and Oishi.
HD void add(Float2& sum, Float2 value) {
  const Float2 high = two_sum(sum.hi, value.hi);
  sum = {high.hi, high.lo + (sum.lo + value.lo)};
}

struct Lanes {
  int lane;

  template <class F>
  HD void each(int count, F body) const {
#ifdef __CUDA_ARCH__
    __syncwarp();  // others may still read what this lane overwrites
    for (int i = lane; i < count; i += kLanes) body(i);
    __syncwarp();
#else
    for (int i = 0; i < count; ++i) body(i);
#endif
  }

  // All lanes get the K sums; body(i, sum) adds element i.
  template <class T, int K, class F>
  HD void reduce(int count, T (&total)[K], F body) const {
#ifdef __CUDA_ARCH__
    for (int k = 0; k < K; ++k) total[k] = T{};
    for (int i = lane; i < count; i += kLanes) body(i, total);
    for (int offset = kLanes / 2; offset > 0; offset /= 2)
      for (int k = 0; k < K; ++k) add(total[k], exchange(total[k], offset));
#else
    T part[kLanes][K] = {};
    for (int i = 0; i < count; ++i) body(i, part[i % kLanes]);
    for (int offset = kLanes / 2; offset > 0; offset /= 2)
      for (int i = 0; i < offset; ++i)
        for (int k = 0; k < K; ++k) add(part[i][k], part[i + offset][k]);
    for (int k = 0; k < K; ++k) total[k] = part[0][k];
#endif
  }

#ifdef __CUDACC__
  __device__ static float exchange(float x, int k) { return __shfl_xor_sync(~0u, x, k); }
  __device__ static Float2 exchange(Float2 x, int k) { return {exchange(x.hi, k), exchange(x.lo, k)}; }
#endif
};

// {sine, cosine}; the CUDA library functions use FP64 for large arguments.
HD Float2 turn(float angle) {
  const float turns = std::floor(angle * 0x1.45f306p-1f + 0.5f), k = turns - 4.0f * std::floor(0.25f * turns);
  const float x = std::fma(turns, 0x1.777a5cp-25f, std::fma(turns, -0x1.921fb6p+0f, angle)), z = x * x;
  const float s = x + x * z * (-1.6666654611e-1f + z * (8.3321608736e-3f - z * 1.9515295891e-4f));
  const float c = 1.0f - 0.5f * z + z * z * (4.1666645683e-2f + z * (-1.3887316255e-3f + z * 2.4433157118e-5f));
  const float quadrants[5] = {s, c, -s, -c, s}, *at = quadrants + (k > 0 ? int(k) : 0);
  return {at[0], at[1]};
}

HD int smaller(int a, int b) { return a < b ? a : b; }

HD float norm3(const float* w) { return std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]); }

// exp([w, v]) = [R | V*v]
HD void se3_exponential(const float* w, float* R, float* V) {
  const float angle = norm3(w), square = angle * angle;
  float a = 1.0f - square / 6.0f, b = 0.5f - square / 24.0f, c = 1.0f / 6.0f - square / 120.0f;
  if (square > 0.01f) {
    const Float2 half = turn(0.5f * angle);
    a = 2.0f * half.hi * half.lo / angle;
    b = 2.0f * half.hi * half.hi / square;
    c = (1.0f - a) / square;
  }
  const float cross[9] = {0.0f, -w[2], w[1], w[2], 0.0f, -w[0], -w[1], w[0], 0.0f};
  for (int i = 0; i < 9; ++i) {
    const float unit = i % 4 == 0 ? 1.0f : 0.0f, twice = w[i / 3] * w[i % 3] - square * unit;
    R[i] = unit + (a * cross[i] + b * twice);
    V[i] = unit + (b * cross[i] + c * twice);
  }
}

HD void transform(const float* m, const float* x, const float* t, float* out) {
  for (int i = 0; i < 3; ++i) out[i] = m[3 * i] * x[0] + m[3 * i + 1] * x[1] + m[3 * i + 2] * x[2] + t[i];
}

HD void to_quaternion(const float* w, float* q) {
  const float half = 0.5f * norm3(w);
  const Float2 both = turn(half);
  q[0] = both.lo;
  for (int i = 0; i < 3; ++i) q[i + 1] = (half > 1e-4f ? 0.5f * both.hi / half : 0.5f) * w[i];
}

// sqrt(rho') * [Jc | Jl | r] and rho(|r|^2)
struct Rows {
  float jc[2][9], jl[2][3], r[2], loss;
};

HD Rows linearize(const float* camera, const float* point, const float* pixel, int loss, float delta) {
  Rows rows;
  float R[9], V[9], x[3], root = 1.0f;
  se3_exponential(camera, R, V);
  transform(R, point, camera + 3, x);
  const float s[2] = {-x[0] / x[2], -x[1] / x[2]}, squared = s[0] * s[0] + s[1] * s[1];
  const float k1 = camera[7], k2 = camera[8], radial = 1.0f + squared * (k1 + squared * k2);
  // An infinite objective rejects the step.
  float focal = camera[6] > 0 ? camera[6] : HUGE_VALF;
  for (int i = 0; i < 2; ++i) rows.r[i] = focal * radial * s[i] - pixel[i];
  rows.loss = rows.r[0] * rows.r[0] + rows.r[1] * rows.r[1];
  if (loss == RBA_LOSS_HUBER && rows.loss > delta * delta) {
    const float norm = std::sqrt(rows.loss);
    root = std::sqrt(delta / norm);
    rows.loss = delta * (2.0f * norm - delta);
  }
  focal *= root;
  const float curve = 2.0f * (k1 + 2.0f * k2 * squared);
  for (int i = 0; i < 2; ++i) {
    float *jc = rows.jc[i], *d = jc + 3;  // d: derivative by x
    for (int j = 0; j < 2; ++j) d[j] = -focal * ((i == j ? radial : 0.0f) + curve * s[i] * s[j]) / x[2];
    d[2] = d[0] * s[0] + d[1] * s[1];
    for (int j = 0; j < 3; ++j) {
      const int k = (j + 1) % 3, l = (j + 2) % 3;
      jc[j] = x[k] * d[l] - x[l] * d[k];
      rows.jl[i][j] = d[0] * R[j] + d[1] * R[j + 3] + d[2] * R[j + 6];
    }
    jc[6] = root * radial * s[i];
    jc[7] = focal * squared * s[i];
    jc[8] = jc[7] * squared;
    rows.r[i] *= root;
  }
  return rows;
}

// Damped QR of a landmark Jacobian. The arrays hold one block of `stride` rows, column by column.
struct LandmarkQr {
  const Lanes& lanes;
  int stride;
  float *jc, *jl, *q, *y, *z;

  HD LandmarkQr(const Lanes& team, float* memory, int rows)
      : lanes(team), stride(rows), jc(memory), jl(jc + 9 * rows), q(jl + 3 * rows), y(q + 3 * rows), z(y + rows) {}

  // Householder QR of jl into R and the thin q.
  HD void factor(int rows, float (&R)[3][3]) const {
    float beta[3] = {}, sum[1];
    auto dot = [&](int c, const float* target) {
      const float* v = jl + c * stride;
      lanes.reduce(rows, sum, [&](int i, float* s) { s[0] += i < c ? 0.0f : v[i] * target[i]; });
      return sum[0];
    };
    auto reflect = [&](int c, float* target) {
      const float *v = jl + c * stride, gain = beta[c] * dot(c, target);
      lanes.each(rows, [&](int i) { target[i] -= i < c ? 0.0f : gain * v[i]; });
    };
    for (int c = 0; c < 3; ++c) {
      float* v = jl + c * stride;
      const float norm = std::sqrt(dot(c, v)), pivot = v[c];
      for (int i = 0; i < 3; ++i) R[i][c] = i < c ? v[i] : 0.0f;
      R[c][c] = pivot > 0 ? -norm : norm;
      beta[c] = norm > 0 ? 1.0f / (norm * (norm + std::fabs(pivot))) : 0.0f;
      lanes.each(3, [&](int i) { v[i] = i == c ? pivot - R[c][c] : v[i]; });
      for (int k = c + 1; k < 3; ++k) reflect(c, jl + k * stride);
    }
    for (int k = 0; k < 3; ++k) lanes.each(rows, [&](int i) { q[k * stride + i] = i == k ? 1.0f : 0.0f; });
    for (int c = 2; c >= 0; --c)
      for (int k = c; k < 3; ++k) reflect(c, q + k * stride);
  }

  // z = keep*y - Q1*Q1^T y, with damping rows diag(root), and step = -R^-1 Q1^T y. load fills jl and y of
  // a block, store reads z.
  template <class Load, class Store>
  HD void project(int total, const float (&root)[3], float keep, float* links, Load load, Store store,
                  float (&step)[3]) const {
    const int last = (total - 1) / stride;  // block; 0 without observations
    float upper[3][10] = {}, R[3][3], c[3];
    // Givens rotations of R into upper: triangle(3), at first the damping rows, Q1^T y(1), transform(6).
    for (int i = 0; i < 3; ++i) upper[i][i] = root[i];
    auto merge = [&] {
      for (int i = 0; i < 18; ++i) upper[i / 6][4 + i % 6] = i % 7 == 0 ? 1.0f : 0.0f;
      for (int row = 0; row < 3; ++row) {
        float lower[10] = {R[row][0], R[row][1], R[row][2], c[row]};
        lower[7 + row] = 1.0f;
        for (int k = row; k < 3; ++k) {
          const float radius = std::hypot(upper[k][k], lower[k]);
          if (!(radius > 0)) continue;
          const float cosine = upper[k][k] / radius, sine = lower[k] / radius;
          for (int j = k; j < 10; ++j) {
            const float above = upper[k][j], below = lower[j];
            upper[k][j] = cosine * above + sine * below;
            lower[j] = cosine * below - sine * above;
          }
        }
      }
    };
    // One loop forwards and then backwards compiles the QR only once.
    for (int visit = 0; visit <= 2 * last; ++visit) {
      const int b = smaller(visit, 2 * last - visit), rows = smaller(total - b * stride, stride);
      for (int k = 0; k < 3; ++k) lanes.each(3, [&](int i) { jl[k * stride + i] = y[i] = 0.0f; });
      load(b * stride, rows);
      factor(rows < 3 ? 3 : rows, R);
      if (visit <= last) {
        lanes.reduce(rows, c, [&](int i, float* s) {
          for (int k = 0; k < 3; ++k) s[k] += q[k * stride + i] * y[i];
        });
        merge();
        // Only this transform leaves the workspace.
        lanes.each(kLink, [&](int i) { links[b * kLink + i] = upper[i / 6][4 + i % 6]; });
      }
      if (visit < last) continue;
      for (int i = 2; visit == last && i >= 0; --i) {
        c[i] = upper[i][3];
        step[i] = -c[i];
        for (int k = i + 1; k < 3; ++k) step[i] -= upper[i][k] * step[k];
        step[i] /= upper[i][i];
      }
      // Unwinds the merges into coefficients of q.
      float split[6] = {};
      for (int i = 0; i < kLink; ++i) split[i % 6] += links[b * kLink + i] * c[i / 6];
      lanes.each(rows, [&](int i) {
        z[i] = keep * y[i] - (q[i] * split[3] + q[stride + i] * split[4] + q[2 * stride + i] * split[5]);
      });
      store(b * stride, rows);
      for (int k = 0; k < 3; ++k) c[k] = split[k];
    }
  }
};

#define TEAM_PROGRAM HD void operator()(int team, const Lanes& lanes, [[maybe_unused]] float* memory) const

struct Scene {
  int observations, block_rows, loss;
  float delta;
  float *cameras, *position;
  const float* pixels;
  const int *view, *owner;  // camera and landmark
  const int *track_offset, *track_rows, *camera_offset, *camera_rows;

  HD Rows rows(int row) const {
    return linearize(cameras + 9 * view[row], position + 3 * owner[row], pixels + 2 * row, loss, delta);
  }
};

struct LossTerm {
  Scene scene;
  HD Float2 operator()(int i) const { return {0.5f * scene.rows(i).loss, 0.0f}; }
};
struct ProductTerm {
  const float *x, *y;
  HD Float2 operator()(int i) const { return two_prod(x[i], y[i]); }
};
struct PairTerm {
  const Float2* x;
  HD Float2 operator()(int i) const { return x[i]; }
};

template <class Term>
struct SumTerms {
  Term term;
  int count;
  Float2* out;
  TEAM_PROGRAM {
    const int first = team * kChunk;
    Float2 sum[1];
    lanes.reduce(smaller(count - first, kChunk), sum, [&](int i, Float2* s) { add(*s, term(first + i)); });
    lanes.each(1, [&](int) { out[team] = sum[0]; });
  }
};

// out = x + factor * y
struct Combine {
  const float *x, *y;
  float factor;
  float* out;
  int count;
  TEAM_PROGRAM {
    const int first = team * kChunk;
    lanes.each(smaller(count - first, kChunk), [&](int i) { out[i + first] = x[i + first] + factor * y[i + first]; });
  }
};

// J^T r with diag(J^T J) of a landmark (D = 3) or diag(J^T J)^-1/2 of a camera (D = 9).
template <int D>
struct SumNormals {
  Scene scene;
  float *gradient, *diagonal;
  TEAM_PROGRAM {
    const int* offset = D == 9 ? scene.camera_offset : scene.track_offset;
    const int* list = (D == 9 ? scene.camera_rows : scene.track_rows) + offset[team];
    Float2 sum[2 * D];
    lanes.reduce(offset[team + 1] - offset[team], sum, [&](int i, Float2* s) {
      const Rows rows = scene.rows(list[i]);
      for (int k = 0; k < 2 * D; ++k) {
        const float entry = D == 9 ? rows.jc[k / D][k % D] : rows.jl[k / D][k % 3];
        add(s[k % D], two_prod(entry, rows.r[k / D]));
        add(s[D + k % D], two_prod(entry, entry));
      }
    });
    lanes.each(D, [&](int k) {
      gradient[D * team + k] = sum[k].hi + sum[k].lo;
      const float square = sum[D + k].hi + sum[D + k].lo;
      diagonal[D * team + k] = !(square > 0) ? 1.0f : D == 9 ? 1.0f / std::sqrt(square) : square;
    });
  }
};

// The fused operator: terms of Jp^T z and y.z for y = Jp*x + shift*r.
struct ProjectLandmarks {
  Scene scene;
  float keep, shift, damping;
  const float *x, *scale, *diagonal;  // x may be null
  float *links, *terms;
  Float2* curvature;
  float* step;  // optional: minimizes |y + Jl*step|

  TEAM_PROGRAM {
    const int begin = scene.track_offset[team], stride = scene.block_rows, *list = scene.track_rows + begin;
    const LandmarkQr qr(lanes, memory, stride);
    float root[3], move[3];
    for (int k = 0; k < 3; ++k) root[k] = std::sqrt(damping * diagonal[3 * team + k]);
    Float2 total{}, sum[1];
    auto load = [&](int first, int count) {
      lanes.each(count / 2, [&](int i) {
        const int row = list[first / 2 + i], camera = 9 * scene.view[row];
        const Rows rows = scene.rows(row);
        for (int d = 0, at = 2 * i; d < 2; ++d, ++at) {
          float value = shift * rows.r[d];
          for (int k = 0; k < 9; ++k) {
            const float entry = qr.jc[k * stride + at] = rows.jc[d][k] * scale[camera + k];
            if (x) value += entry * x[camera + k];
          }
          for (int k = 0; k < 3; ++k) qr.jl[k * stride + at] = rows.jl[d][k];
          qr.y[at] = value;
        }
      });
    };
    auto store = [&](int first, int count) {
      lanes.reduce(count / 2, sum, [&](int i, Float2* s) {
        const float *z = qr.z + 2 * i, *jc = qr.jc + 2 * i;
        for (int d = 0; d < 2; ++d) add(*s, two_prod(qr.y[2 * i + d], z[d]));
        float* out = terms + 9 * list[first / 2 + i];
        for (int k = 0; k < 9; ++k) out[k] = jc[k * stride] * z[0] + jc[k * stride + 1] * z[1];
      });
      add(total, sum[0]);
    };
    const int rows = 2 * (scene.track_offset[team + 1] - begin), slot = begin / (stride / 2) + team;
    qr.project(rows, root, keep, links + Size(kLink) * slot, load, store, move);
    lanes.each(1, [&](int) { curvature[team] = total; });
    if (step) lanes.each(3, [&](int i) { step[3 * team + i] = move[i]; });
  }
};

struct ProjectColumn {
  const float *jacobian, *attached;
  float *projected, *links;
  int rows, columns, stride;
  TEAM_PROGRAM {
    const LandmarkQr qr(lanes, memory, stride);
    auto load = [&](int first, int count) {
      lanes.each(count, [&](int i) {
        for (int k = 0; k < 3; ++k) qr.jl[k * stride + i] = jacobian[3 * (first + i) + k];
        qr.y[i] = attached[columns * (first + i) + team];
      });
    };
    auto store = [&](int first, int count) {
      lanes.each(count, [&](int i) { projected[columns * (first + i) + team] = qr.z[i]; });
    };
    float unused[3];
    qr.project(rows, {0.0f, 0.0f, 0.0f}, 1.0f, links + Size(kLink) * (rows / stride + 1) * team, load, store, unused);
  }
};

// out = sign * sum(terms) + factor * x; x is not read if factor is 0
struct GatherCameras {
  Scene scene;
  const float *terms, *x;
  float sign, factor;
  float* out;
  TEAM_PROGRAM {
    const int first = scene.camera_offset[team];
    Float2 sum[9];
    lanes.reduce(scene.camera_offset[team + 1] - first, sum, [&](int i, Float2* s) {
      const float* row = terms + 9 * scene.camera_rows[first + i];
      for (int k = 0; k < 9; ++k) add(s[k], Float2{row[k], 0.0f});
    });
    lanes.each(9, [&](int k) {
      out[9 * team + k] = sign * (sum[k].hi + sum[k].lo) + (factor != 0.0f ? factor * x[9 * team + k] : 0.0f);
    });
  }
};

// Cholesky factor L of the damped camera block S Jp^T Jp S.
struct FactorCameras {
  Scene scene;
  const float* scale;
  float damping;
  float* factor;
  TEAM_PROGRAM {
    const int first = scene.camera_offset[team];
    const float* own = scale + 9 * team;
    float L[81];
    lanes.reduce(scene.camera_offset[team + 1] - first, L, [&](int i, float* s) {
      const Rows rows = scene.rows(scene.camera_rows[first + i]);
      for (int k = 0; k < 162; ++k) {
        const int a = k / 9 % 9, b = k % 9;
        s[k % 81] += rows.jc[k / 81][a] * own[a] * (rows.jc[k / 81][b] * own[b]);
      }
    });
    for (int a = 0; a < 9; ++a)
      for (int b = 0; b <= a; ++b) {
        float value = L[9 * a + b] + (a == b ? damping : 0.0f);
        for (int k = 0; k < b; ++k) value -= L[9 * a + k] * L[9 * b + k];
        L[9 * a + b] = a == b ? std::sqrt(value > 1e-7f ? value : 1e-7f) : value / L[10 * b];
      }
    lanes.each(81, [&](int i) { factor[81 * Size(team) + i] = L[i]; });
  }
};

// out = (L*L^T)^-1 * r
struct SolveCameras {
  const float *factor, *r;
  float* out;
  TEAM_PROGRAM {
    const float* L = factor + 81 * Size(team);
    float v[9];
    for (int a = 0; a < 9; ++a) {
      v[a] = r[9 * team + a];
      for (int b = 0; b < a; ++b) v[a] -= L[9 * a + b] * v[b];
      v[a] /= L[10 * a];
    }
    for (int a = 8; a >= 0; --a) {
      for (int b = a + 1; b < 9; ++b) v[a] -= L[9 * b + a] * v[b];
      v[a] /= L[10 * a];
    }
    lanes.each(9, [&](int a) { out[9 * team + a] = v[a]; });
  }
};

// exp(step) * pose, and addition for f, k1 and k2.
struct RetractCameras {
  const float *cameras, *scale, *step;
  float* out;
  TEAM_PROGRAM {
    const float *old = cameras + 9 * team, zero[3] = {};
    float move[9], next[9], R[9], V[9], shift[3], a[4], b[4], q[4];
    for (int k = 0; k < 9; ++k) move[k] = scale[9 * team + k] * step[9 * team + k], next[k] = old[k] + move[k];
    se3_exponential(move, R, V);
    transform(V, move + 3, zero, shift);
    transform(R, old + 3, shift, next + 3);
    to_quaternion(move, a);
    to_quaternion(old, b);
    q[0] = a[0] * b[0] - (a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
    for (int i = 1; i < 4; ++i) {
      const int j = i % 3 + 1, k = j % 3 + 1;
      q[i] = (a[0] * b[i] + b[0] * a[i]) + (a[j] * b[k] - a[k] * b[j]);
    }
    const float sine = norm3(q + 1), sign = q[0] < 0 ? -1.0f : 1.0f;
    const float gain = sine > 0 ? 2.0f * std::atan2(sine, sign * q[0]) / sine : 2.0f;
    for (int i = 0; i < 3; ++i) next[i] = sign * gain * q[i + 1];
    lanes.each(9, [&](int k) { out[9 * team + k] = next[k]; });
  }
};

}
