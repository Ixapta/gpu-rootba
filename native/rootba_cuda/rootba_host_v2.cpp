// Serial host fallback of ABI v2. As in the v4 engine, state, projection and sums are Float2 (hi + lo) and the
// operators use an FP32 Jacobian. The gradient is Float2; angles use the FP64 libm.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <vector>

#include "rootba_abi_v2.h"

namespace {

constexpr int kDenseMaxCameras = 512;
constexpr float kMaxJacobian = 1e18f;  // larger entries are masked
constexpr float kMinDamping = 1e-7f, kMaxDamping = 1e8f;
constexpr float kGradientTolerance = 5e-4f;                     // absolute
constexpr double kObjectiveTolerance = 1e-7, kRounding = 1e-12;  // relative

struct Float2 {
  float hi, lo;
  Float2(float high = 0.0f, float low = 0.0f) : hi(high), lo(low) {}
  explicit operator float() const { return hi + lo; }
};
using Size = std::size_t;
using Vector = std::vector<float>;
using Vector2 = std::vector<Float2>;

Float2 split(double value) {
  const float high = float(value);
  return {high, float(value - high)};
}
double merge(Float2 a) { return double(a.hi) + a.lo; }

Float2 quick_sum(float a, float b) {
  const float sum = a + b;
  return {sum, b - (sum - a)};
}
Float2 two_sum(float a, float b) {
  const float sum = a + b, shifted = sum - a;
  return {sum, (a - (sum - shifted)) + (b - shifted)};
}
Float2 two_prod(float a, float b) {
  const float product = a * b;
  return {product, std::fma(a, b, -product)};
}
Float2 operator-(Float2 a) { return {-a.hi, -a.lo}; }
Float2 operator+(Float2 a, Float2 b) {
  const Float2 high = two_sum(a.hi, b.hi), low = two_sum(a.lo, b.lo);
  const Float2 sum = quick_sum(high.hi, high.lo + low.hi);
  return quick_sum(sum.hi, sum.lo + low.lo);
}
Float2 operator-(Float2 a, Float2 b) { return a + -b; }
Float2 operator*(Float2 a, Float2 b) {
  const Float2 product = two_prod(a.hi, b.hi);
  return quick_sum(product.hi, product.lo + (a.hi * b.lo + a.lo * b.hi));
}
Float2 operator/(Float2 a, Float2 b) {
  const float first = a.hi / b.hi;
  return quick_sum(first, float(a - b * first) / b.hi);
}
void operator+=(Float2& a, Float2 b) { a = a + b; }
void operator-=(Float2& a, Float2 b) { a = a - b; }
Float2 root(Float2 a) {
  if (!(a.hi > 0.0f)) return {};
  const float first = std::sqrt(a.hi);
  return quick_sum(first, float(a - two_prod(first, first)) / (2.0f * first));
}
Float2 square3(const Float2* v) { return v[0] * v[0] + v[1] * v[1] + v[2] * v[2]; }

void to_quaternion(const Float2* w, Float2* q) {
  const double half = 0.5 * merge(root(square3(w)));
  const Float2 gain = split(half > 0.0 ? 0.5 * std::sin(half) / half : 0.5);
  q[0] = split(std::cos(half));
  for (int i = 0; i < 3; ++i) q[i + 1] = gain * w[i];
}

void to_matrix(const Float2* q, Float2* R) {
  const Float2 *v = q + 1, square = square3(v);
  const Float2 cross[9] = {{}, -v[2], v[1], v[2], {}, -v[0], -v[1], v[0], {}};
  for (int i = 0; i < 9; ++i) {
    const Float2 half = q[0] * cross[i] + v[i / 3] * v[i % 3];
    R[i] = i % 4 == 0 ? (half - square) * 2.0f + 1.0f : half * 2.0f;
  }
}

void to_angle_axis(const Float2* q, Float2* w) {
  const double sine = merge(root(square3(q + 1))), cosine = merge(q[0]);
  const Float2 gain = split(sine > 0.0 ? 2.0 * std::atan(sine / cosine) / sine : 2.0);  // the shorter rotation
  for (int i = 0; i < 3; ++i) w[i] = q[i + 1] * gain;
}

void transform(const Float2* R, const Float2* x, const Float2* t, Float2* out) {
  for (int i = 0; i < 3; ++i) out[i] = R[3 * i] * x[0] + R[3 * i + 1] * x[1] + R[3 * i + 2] * x[2] + t[i];
}

// L of A = L L^T in the lower triangle of A.
void cholesky(Float2* A, int n) {
  for (int a = 0; a < n; ++a)
    for (int b = 0; b <= a; ++b) {
      Float2& entry = A[n * a + b];
      for (int k = 0; k < b; ++k) entry -= A[n * a + k] * A[n * b + k];
      entry = a > b ? entry / A[n * b + b] : root(entry.hi > 1e-12f ? entry : 1e-12f);
    }
}

// v <- (L L^T)^-1 v
void substitute(const Float2* L, Float2* v, int n) {
  for (int a = 0; a < n; ++a) {
    for (int b = 0; b < a; ++b) v[a] -= L[n * a + b] * v[b];
    v[a] = v[a] / L[n * a + a];
  }
  for (int a = n - 1; a >= 0; --a) {
    for (int b = a + 1; b < n; ++b) v[a] -= L[n * b + a] * v[b];
    v[a] = v[a] / L[n * a + a];
  }
}

struct Projection {
  Float2 R[9], local[3], slope[2], squared, radial, residual[2], loss, weight = 1.0f;  // weight is sqrt(rho')
};

// One residual's Jacobian in scaled columns: nine of the camera, three of the landmark.
struct Row {
  Size camera, point;  // offsets in the state
  Float2 pixel, y;
  float j[12];
  Size column(int k) const { return (k < 9 ? camera : point - 9) + k; }
};

void check(bool condition, rba_status status) {
  if (!condition) throw status;
}

void check_struct(const auto* value) {
  check(value, RBA_NULL_POINTER);
  check(value->struct_size == sizeof(*value), RBA_STRUCT_SIZE);
}

void check_finite(const auto* values, Size count) {
  for (Size i = 0; i < count; ++i) check(std::isfinite(float(values[i])), RBA_NON_FINITE_INPUT);
}

void check_inputs(const rba_problem_f64* p, const rba_settings* s) {
  check_struct(p);
  check_struct(s);
  check(p->cameras && p->points && p->observations && p->camera_index && p->point_index, RBA_NULL_POINTER);
  // Unsigned, a negative value is too large.
  bool valid = s->damping_decrease < 1.0f && s->damping_increase > 1.0f && s->pcg_tolerance < 1.0f &&
               Size(s->loss) <= RBA_LOSS_HUBER && Size(s->preconditioner) <= RBA_POWER_SERIES &&
               Size(s->power_order) <= 16 && s->max_lm_steps > 0 && s->max_pcg_iterations > 0 &&
               s->qr_block_rows >= 8 && s->qr_block_rows <= 128 && s->qr_block_rows % 2 == 0;
  for (float value : {s->huber_delta, s->initial_damping, s->damping_decrease, s->damping_increase, s->pcg_tolerance,
                      s->pcg_restart_threshold})
    valid = valid && value > 0.0f && value < HUGE_VALF;
  check(valid, RBA_UNSUPPORTED_SETTING);
  for (int count : {p->camera_count, p->point_count, p->observation_count})
    check(count > 0 && count <= 100000000, RBA_INVALID_COUNT);
  const Size cameras = p->camera_count, points = p->point_count, count = p->observation_count;
  for (Size i = 0; i < count; ++i)
    check(Size(p->camera_index[i]) < cameras && Size(p->point_index[i]) < points, RBA_INDEX_OUT_OF_RANGE);
  check_finite(p->cameras, 9 * cameras);
  check_finite(p->points, 3 * points);
  check_finite(p->observations, 2 * count);
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

float dot(const Vector& a, const Vector& b) {
  Float2 sum;
  for (Size i = 0; i < a.size(); ++i) sum += two_prod(a[i], b[i]);
  return float(sum);
}

// a + factor * b
Vector combine(Vector a, float factor, const Vector& b) {
  for (Size i = 0; i < a.size(); ++i) a[i] += factor * b[i];
  return a;
}

Vector rounded(const Vector2& a) { return {a.begin(), a.end()}; }

class Engine {
 public:
  Float2 cost;
  float slope = 0.0f;  // |J^T r|_inf

  Engine(const rba_problem_f64& p, const rba_settings& settings)
      : s(settings), points(p.point_count), size(9 * Size(p.camera_count)), dense(p.camera_count <= kDenseMaxCameras),
        damping(s.initial_damping), tracks(points), scale(size + 3 * points), step(3 * points), landmarks(9 * points),
        state(scale.size()) {
    for (Size i = 0; i < 2 * Size(p.observation_count); ++i) {
      const Size camera = p.camera_index[i / 2], point = p.point_index[i / 2];
      tracks[point].push_back({9 * camera, size + 3 * point, split(p.observations[i]), {}, {}});
    }
    for (Size i = 0; i < scale.size(); ++i) state[i] = split(i < size ? p.cameras[i] : p.points[i - size]);
    cost = objective(state, bad_obs);
    check(bad_obs == 0 && std::isfinite(float(cost)), RBA_UNDEFINED_OBJECTIVE);
    linearize();
    setup_ms = now_ms() - start;
  }

  // Relative difference at x, before rounding to FP32.
  double compare(const Vector& x) {
    factor();
    Vector2 image = project(x, 0.0f), error = apply_dense(x);
    for (Size i = 0; i < size; ++i) error[i] -= image[i];
    const Vector a = rounded(error), b = rounded(image);
    return std::sqrt(dot(a, a) / std::max(dot(b, b), 1e-30f));
  }

  void solve(rba_result_f64& result) {
    const float target = std::min(kGradientTolerance, 1e-6f * slope);
    int steps = 0, iterations = 0, stop = slope > 0.0f ? RBA_STOP_LIMIT : RBA_STOP_GRADIENT;
    for (; stop == RBA_STOP_LIMIT && steps < s.max_lm_steps; ++steps) {
      factor();
      Vector x(size);
      iterations += conjugate_gradients(combine(x, -1.0f, rounded(project(x, 1.0f))), x);
      project(x, 1.0f);
      Vector2 trial = retract(x);
      int bad = 0;
      Float2 next = objective(trial, bad);
      const double gain = bad > 0 ? -HUGE_VAL : merge(cost - next), noise = kRounding * merge(cost);
      bool accepted = false;
      if (gain >= -noise) {
        const float last = slope;
        std::swap(state, trial), std::swap(cost, next);
        linearize();
        accepted = gain > noise || slope < last;  // the gradient resolves what the objective rounds away
        if (!accepted) state = trial, cost = next, linearize();
      }
      if (accepted) {
        damping = std::max(damping * s.damping_decrease, kMinDamping);
        if (slope <= kGradientTolerance && gain <= kObjectiveTolerance * merge(cost)) stop = RBA_STOP_OBJECTIVE;
        if (slope <= target) stop = RBA_STOP_GRADIENT;
      } else {
        damping *= s.damping_increase;
        if (damping > kMaxDamping) stop = RBA_STOP_DAMPING;
      }
    }
    for (Size i = 0; i < scale.size(); ++i)
      (i < size ? result.cameras[i] : result.points[i - size]) = merge(state[i]);
    result = {result.struct_size, stop, steps, iterations, applications, bad_obs, jac_masked, dense,
              merge(cost), setup_ms, now_ms() - start - setup_ms, 0, result.cameras, result.points};
  }

 private:
  double start = now_ms(), setup_ms;
  const rba_settings s;
  const Size points, size;  // size counts camera parameters
  const bool dense;
  float damping;
  std::vector<std::vector<Row>> tracks;  // two rows per observation of each landmark
  Vector scale, step;  // reciprocal column norms; landmark step of the last projection
  Vector2 blocks, landmarks, schur, gradient;  // the first two hold Cholesky factors
  Vector2 state;  // all camera parameters, then all points
  int bad_obs = 0, jac_masked = 0, applications = 0;

  Projection observe(const Vector2& at, const Row* pair) const {
    Projection p;
    const Float2 *camera = &at[pair->camera], delta = s.huber_delta;
    Float2 q[4];
    to_quaternion(camera, q);
    to_matrix(q, p.R);
    transform(p.R, &at[pair->point], camera + 3, p.local);
    for (int i = 0; i < 2; ++i) p.slope[i] = -p.local[i] / p.local[2];
    p.squared = p.slope[0] * p.slope[0] + p.slope[1] * p.slope[1];
    p.radial = 1.0f + p.squared * (camera[7] + p.squared * camera[8]);
    for (int i = 0; i < 2; ++i) p.residual[i] = camera[6] * p.radial * p.slope[i] - pair[i].pixel;
    p.loss = p.residual[0] * p.residual[0] + p.residual[1] * p.residual[1];
    if (s.loss == RBA_LOSS_HUBER && (p.loss - delta * delta).hi > 0.0f) {
      const Float2 norm = root(p.loss);
      p.weight = root(delta / norm);
      p.loss = delta * (norm * 2.0f - delta);
    }
    if (!(camera[6].hi > 0.0f)) p.loss = NAN;
    return p;
  }

  Float2 objective(const Vector2& at, int& bad) const {
    Float2 sum;
    for (const auto& track : tracks)
      for (Size i = 0; i < track.size(); i += 2) {
        const Float2 loss = observe(at, &track[i]).loss;
        const bool usable = std::isfinite(float(loss));
        bad += !usable;
        if (usable) sum += loss * 0.5f;
      }
    return sum;
  }

  void differentiate(Row* pair) {
    const Projection p = observe(state, pair);
    const Float2 *camera = &state[pair->camera], *R = p.R, *x = p.local, *v = p.slope, focal = camera[6] * p.weight;
    const Float2 curve = (camera[7] + camera[8] * p.squared * 2.0f) * 2.0f;
    Float2 slopes[12];
    bool usable = true;
    for (int i = 0; i < 2; ++i) {
      Float2 d[3], j[12];  // d: derivative by the local point
      for (int k = 0; k < 2; ++k) d[k] = -focal * ((i == k ? p.radial : 0.0f) + curve * v[i] * v[k]) / x[2];
      d[2] = d[0] * v[0] + d[1] * v[1];
      for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3, c = (a + 2) % 3;
        j[a] = x[b] * d[c] - x[c] * d[b];
        j[3 + a] = d[a];
        j[9 + a] = d[0] * R[a] + d[1] * R[a + 3] + d[2] * R[a + 6];
      }
      j[6] = p.radial * v[i] * p.weight;
      j[7] = focal * p.squared * v[i];
      j[8] = j[7] * p.squared;
      for (int k = 0; k < 12; ++k) {
        pair[i].j[k] = float(j[k]);
        usable = usable && std::fabs(pair[i].j[k]) <= kMaxJacobian;
        slopes[k] += j[k] * (p.residual[i] * p.weight);
      }
    }
    jac_masked += !usable;
    for (int k = 0; k < 12; ++k) {
      const Size at = pair->column(k);
      if (usable) gradient[at] += slopes[k];
      else pair[0].j[k] = pair[1].j[k] = 0.0f;
      scale[at] = std::hypot(scale[at], pair[0].j[k], pair[1].j[k]);
    }
  }

  void linearize() {
    jac_masked = 0;
    gradient.assign(scale.size(), 0.0f);
    scale.assign(scale.size(), 0.0f);
    for (auto& track : tracks)
      for (Size i = 0; i < track.size(); i += 2) differentiate(&track[i]);
    slope = 0.0f;
    for (Size i = 0; i < scale.size(); ++i) {
      check(std::isfinite(float(gradient[i])), RBA_UNDEFINED_OBJECTIVE);
      slope = std::max(slope, std::fabs(float(gradient[i])));
      scale[i] = scale[i] > 0.0f ? 1.0f / scale[i] : 1.0f;
      gradient[i] = gradient[i] * scale[i];
    }
    for (auto& track : tracks)
      for (Row& row : track)
        for (int k = 0; k < 12; ++k) row.j[k] *= scale[row.column(k)];
  }

  void factor() {
    blocks.assign(9 * size, 0.0f);
    for (Size p = 0; p < points; ++p) {
      Float2* V = &landmarks[9 * p];
      for (int k = 0; k < 9; ++k) V[k] = k % 4 == 0 ? damping : 0.0f;
      for (const Row& row : tracks[p]) {
        for (int k = 0; k < 81; ++k) blocks[9 * row.camera + k] += two_prod(row.j[k / 9], row.j[k % 9]);
        for (int k = 0; k < 9; ++k) V[k] += two_prod(row.j[9 + k / 3], row.j[9 + k % 3]);
      }
      cholesky(V, 3);
    }
    for (Size i = 0; i < size; ++i) blocks[9 * i + i % 9] += damping;
    for (Size c = 0; c < size; c += 9) cholesky(&blocks[9 * c], 9);
    if (dense) assemble_schur();
  }

  // S = Jc^T (I - Jl V^-1 Jl^T) Jc + damping, V = Jl^T Jl + damping; shares only the rows with project().
  void assemble_schur() {
    schur.assign(size * size, 0.0f);
    for (Size i = 0; i < size; ++i) schur[i * size + i] = damping;
    for (const auto& track : tracks) {
      Float2 V[9] = {damping, {}, {}, {}, damping, {}, {}, {}, damping};
      for (const Row& a : track)
        for (int k = 0; k < 9; ++k) V[k] += two_prod(a.j[9 + k / 3], a.j[9 + k % 3]);
      cholesky(V, 3);
      for (const Row& a : track) {
        Float2 v[3] = {a.j[9], a.j[10], a.j[11]};
        substitute(V, v, 3);
        for (const Row& b : track) {
          const Float2 core = (&a == &b ? 1.0f : 0.0f) - (v[0] * b.j[9] + v[1] * b.j[10] + v[2] * b.j[11]);
          for (int k = 0; k < 9; ++k) {
            const Float2 left = core * a.j[k];
            Float2* out = &schur[(a.camera + k) * size + b.camera];
            for (int l = 0; l < 9; ++l) out[l] += left * b.j[l];
          }
        }
      }
    }
  }

  Vector2 apply_dense(const Vector& x) {
    ++applications;
    Vector2 out(size);
    for (Size i = 0; i < size; ++i)
      for (Size j = 0; j < size; ++j) out[i] += schur[i * size + j] * x[j];
    return out;
  }

  Vector apply(const Vector& x) { return rounded(dense ? apply_dense(x) : project(x, 0.0f)); }

  // Matrix-free Jc^T (y - Jl u) + damping * x + shift * gc for y = Jc x, u = V^-1 (Jl^T y + shift * gl) and the
  // gradient (gc, gl); stores the step -u.
  Vector2 project(const Vector& x, float shift) {
    ++applications;
    Vector2 sums(size);
    for (Size i = 0; i < size; ++i) sums[i] = shift * gradient[i] + two_prod(damping, x[i]);
    for (Size p = 0; p < points; ++p) {
      Float2 u[3];
      for (int k = 0; k < 3; ++k) u[k] = shift * gradient[size + 3 * p + k];
      for (Row& row : tracks[p]) {
        row.y = {};
        for (int k = 0; k < 9; ++k) row.y += two_prod(row.j[k], x[row.camera + k]);
        for (int k = 0; k < 3; ++k) u[k] += row.y * row.j[9 + k];
      }
      substitute(&landmarks[9 * p], u, 3);
      for (const Row& row : tracks[p]) {
        const Float2 z = row.y - (u[0] * row.j[9] + u[1] * row.j[10] + u[2] * row.j[11]);
        for (int k = 0; k < 9; ++k) sums[row.camera + k] += z * row.j[k];
      }
      for (int k = 0; k < 3; ++k) step[3 * p + k] = -float(u[k]) * scale[size + 3 * p + k];
    }
    return sums;
  }

  Vector solve_blocks(const Vector& r) const {
    Vector2 v(r.begin(), r.end());
    for (Size c = 0; c < size; c += 9) substitute(&blocks[9 * c], &v[c], 9);
    return rounded(v);
  }

  // B r or sum_{i <= order} (I - B S)^i B r, where B inverts the damped camera blocks.
  Vector precondition(const Vector& r) {
    Vector z = solve_blocks(r);
    for (int i = 0; s.preconditioner == RBA_POWER_SERIES && i < s.power_order; ++i)
      z = combine(z, 1.0f, solve_blocks(combine(r, -1.0f, apply(z))));
    return z;
  }

  // Solves S x = r from x = 0.
  int conjugate_gradients(Vector r, Vector& x) {
    const float limit = s.pcg_tolerance * s.pcg_tolerance * dot(r, r);
    Vector z = precondition(r), p = z;
    float rz = dot(r, z);
    int iterations = 0;
    while (iterations < s.max_pcg_iterations && rz > 0.0f) {
      const Vector image = apply(p);
      const float curved = dot(p, image);
      if (!(curved > 0.0f)) break;
      ++iterations;
      x = combine(x, rz / curved, p);
      r = combine(r, -rz / curved, image);
      if (dot(r, r) <= limit) break;
      const float mixed = std::fabs(dot(r, z));  // Powell's restart test
      z = precondition(r);
      const float next = dot(r, z);
      p = combine(z, mixed > s.pcg_restart_threshold * next ? 0.0f : next / rz, p);
      rz = next;
    }
    return iterations;
  }

  // T <- [exp(omega) | v] * T
  Vector2 retract(const Vector& x) const {
    Vector2 next = state;
    for (Size c = 0; c < size; c += 9) {
      Float2 move[6], a[4], b[4], both[4], R[9];
      const Float2* pose = &state[c];
      for (int k = 0; k < 6; ++k) move[k] = two_prod(scale[c + k], x[c + k]);
      to_quaternion(move, a);
      to_quaternion(pose, b);
      to_matrix(a, R);
      both[0] = a[0] * b[0] - (a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
      for (int i = 1; i < 4; ++i) {
        const int j = i % 3 + 1, k = j % 3 + 1;
        both[i] = (a[0] * b[i] + b[0] * a[i]) + (a[j] * b[k] - a[k] * b[j]);
      }
      to_angle_axis(both, &next[c]);
      transform(R, pose + 3, move + 3, &next[c + 3]);
      for (Size i = c + 6; i < c + 9; ++i) next[i] += two_prod(scale[i], x[i]);
    }
    for (Size i = 0; i < step.size(); ++i) next[size + i] += step[i];
    return next;
  }
};

// Only checks and allocations throw.
int32_t guarded(auto body) noexcept {
  try {
    body();
    return RBA_OK;
  } catch (rba_status status) {
    return status;
  } catch (...) {
    return RBA_OUT_OF_MEMORY;
  }
}

}  // namespace

uint32_t rba_abi_version(void) { return RBA_ABI_VERSION; }
int32_t rba_backend_kind(void) { return RBA_BACKEND_HOST; }

int32_t rba_evaluate_f64(const rba_problem_f64* p, const rba_settings* s, double* result) {
  return guarded([&] {
    check(result, RBA_NULL_POINTER);
    check_inputs(p, s);
    const Engine engine(*p, *s);
    result[0] = merge(engine.cost), result[1] = engine.slope;
  });
}

int32_t rba_solve_f64(const rba_problem_f64* p, const rba_settings* s, rba_result_f64* result) {
  return guarded([&] {
    check_struct(result);
    check(result->cameras && result->points, RBA_NULL_POINTER);
    check_inputs(p, s);
    Engine(*p, *s).solve(*result);
  });
}

int32_t rba_compare_dense_implicit(const rba_problem_f64* p, const rba_settings* s, const float* x, double* rel_err) {
  return guarded([&] {
    check(x && rel_err, RBA_NULL_POINTER);
    check_inputs(p, s);
    check(p->camera_count <= kDenseMaxCameras, RBA_UNSUPPORTED_SETTING);
    check_finite(x, 9 * p->camera_count);
    *rel_err = Engine(*p, *s).compare({x, x + 9 * p->camera_count});
  });
}
