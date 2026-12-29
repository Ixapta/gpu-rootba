// LM / PCG driver and C ABI, included by rootba_cuda.cu. Compiled alone, this is the host backend: a
// correctness fallback whose timings say nothing about a GPU.
#include <algorithm>
#include <new>
#include <vector>

#include "rootba_kernel.hpp"

namespace rba {

void check(bool condition, rba_status status) {
  if (!condition) throw status;
}

#ifndef RBA_CUDA_BACKEND
class Backend {
 public:
  static constexpr int kKind = RBA_BACKEND_HOST;

  template <class T>
  T* allocate(Size count) {
    memory_.emplace_back(count * sizeof(T), std::byte{0xff});  // NaN: device memory is not cleared
    return reinterpret_cast<T*>(memory_.back().data());
  }
  template <class T>
  T* store(const T* source, Size count) {
    return std::copy_n(source, count, allocate<T>(count)) - count;
  }
  template <class T>
  void load(T* target, const T* source, Size count) {
    std::copy_n(source, count, target);
  }
  template <class Program>
  void run(int teams, const Program& program, int floats = 0) {
    std::vector<float> workspace(floats, NAN);
    for (int team = 0; team < teams; ++team) program(team, Lanes{0}, workspace.data());
  }

 private:
  std::vector<std::vector<std::byte>> memory_;
};
#endif

void check_finite(const float* values, Size count) {
  check(std::all_of(values, values + count, [](float v) { return std::isfinite(v); }), RBA_NON_FINITE_INPUT);
}

template <class T>
void check_struct(const T* value) {
  check(value, RBA_NULL_POINTER);
  check(value->struct_size == sizeof(T), RBA_STRUCT_SIZE);
}

void check_setting(bool condition) { check(condition, RBA_UNSUPPORTED_SETTING); }

void check_block_rows(int rows) { check_setting(rows >= 8 && rows <= 128 && rows % 2 == 0); }

void check_inputs(const rba_problem* problem, const rba_settings* settings) {
  check_struct(problem);
  check_struct(settings);
  const auto& p = *problem;
  const auto& s = *settings;
  check(p.cameras && p.points && p.observations && p.camera_index && p.point_index, RBA_NULL_POINTER);
  check_block_rows(s.qr_block_rows);
  for (float value : {s.huber_delta, s.initial_damping, s.damping_decrease, s.damping_increase, s.pcg_tolerance,
                      s.pcg_restart_threshold})
    check_setting(value > 0 && value < HUGE_VALF);
  check_setting(s.damping_decrease < 1 && s.damping_increase > 1 && s.pcg_tolerance < 1);
  check_setting(s.loss == RBA_LOSS_L2 || s.loss == RBA_LOSS_HUBER);
  check_setting(s.preconditioner == RBA_BLOCK_JACOBI || s.preconditioner == RBA_POWER_SERIES);
  check_setting(s.power_order >= 0 && s.power_order <= 16 && s.max_lm_steps > 0 && s.max_pcg_iterations > 0);
  for (int count : {p.camera_count, p.point_count, p.observation_count})
    check(count > 0 && count <= 100000000, RBA_INVALID_COUNT);
  for (int i = 0; i < p.observation_count; ++i) {
    const int camera = p.camera_index[i], point = p.point_index[i];
    check(camera >= 0 && camera < p.camera_count && point >= 0 && point < p.point_count, RBA_INDEX_OUT_OF_RANGE);
  }
  check_finite(p.cameras, 9 * p.camera_count);
  check_finite(p.points, 3 * p.point_count);
  check_finite(p.observations, 2 * p.observation_count);
}

int chunks(int count) { return (count - 1) / kChunk + 1; }

template <class Term>
Float2 sum_terms(Backend& device, Term term, int count, Float2* partial) {
  std::vector<Float2> parts(chunks(count));
  device.run(chunks(count), SumTerms<Term>{term, count, partial});
  device.load(parts.data(), partial, parts.size());
  Float2 sum{};
  for (Float2 part : parts) add(sum, part);
  return two_sum(sum.hi, sum.lo);
}

// Counting sort; returns the offset of each group.
std::vector<int> group_rows(const int* key, int count, int groups, std::vector<int>& order) {
  std::vector<int> offset(groups + 1);
  for (int i = 0; i < count; ++i) ++offset[key[i] + 1];
  for (int i = 0; i < groups; ++i) offset[i + 1] += offset[i];
  std::vector<int> next(offset);
  order.resize(count);
  for (int i = 0; i < count; ++i) order[next[key[i]]++] = i;
  return offset;
}

class Engine : public Backend {
  static constexpr float kMinDamping = 1e-7f, kMaxDamping = 1e8f, kObjectiveTolerance = 1e-7f;

 public:
  const rba_settings s;
  const int cameras, points, size;
  Float2 cost;
  float slope;  // |J^T r|_inf

  Engine(const rba_problem& p, const rba_settings& settings)
      : s(settings), cameras(p.camera_count), points(p.point_count), size(9 * cameras) {
    const int N = p.observation_count;
    std::vector<int> track_rows, camera_rows;
    const auto tracks = group_rows(p.point_index, N, points, track_rows);
    const auto views = group_rows(p.camera_index, N, cameras, camera_rows);
    auto keep = [&](const std::vector<int>& list) { return store(list.data(), list.size()); };
    scene = {N, s.qr_block_rows, s.loss, s.huber_delta, store(p.cameras, size), store(p.points, 3 * points),
             store(p.observations, 2 * N), store(p.camera_index, N), store(p.point_index, N), keep(tracks),
             keep(track_rows), keep(views), keep(camera_rows)};
    gradient = floats(size + 3 * points), scale = floats(size);
    point_square = floats(3 * points), terms = floats(9 * N);
    links = floats(kLink * (Size(N) / (s.qr_block_rows / 2) + points + 1));
    curvature = allocate<Float2>(points);
    partial = allocate<Float2>(chunks(std::max({size, 3 * points, N})));
    cost = objective(scene), slope = differentiate();
    check(std::isfinite(cost.hi), RBA_UNDEFINED_OBJECTIVE);
  }

  // The operator of rba_apply_operator; returns x . out.
  float apply(const float* x, float damping, float* out) {
    project(1.0f, 0.0f, damping, x);
    gather(1.0f, damping, x, out);
    return sum_terms(*this, PairTerm{curvature}, points, partial).hi + damping * dot(x, x);
  }

  void solve(rba_result& result) {
    float *x = floats(size), *r = floats(size), *z = floats(size), *p = floats(size), *image = floats(size);
    float *factor = floats(81 * Size(cameras)), *step = floats(3 * points);
    Scene trial = scene;
    trial.cameras = floats(size), trial.position = floats(3 * points);
    const float target = 1e-6f * slope;
    float damping = s.initial_damping;
    int steps = 0, iterations = 0, stop = slope > 0 ? RBA_STOP_LIMIT : RBA_STOP_GRADIENT;

    // Block-Jacobi or sum_{i<=order} (U^-1 W)^i U^-1, W = Jp^T Q1*Q1^T Jp.
    auto precondition = [&] {
      run(cameras, SolveCameras{factor, r, z});
      for (int i = 0; s.preconditioner == RBA_POWER_SERIES && i < s.power_order; ++i) {
        project(0.0f, 0.0f, damping, z);
        gather(-1.0f, 1.0f, r, image);
        run(cameras, SolveCameras{factor, image, z});
      }
      return dot(r, z);
    };
    for (; stop == RBA_STOP_LIMIT && steps < s.max_lm_steps; ++steps) {
      project(1.0f, 1.0f, damping, nullptr);
      gather(-1.0f, 0.0f, nullptr, r);
      run(cameras, FactorCameras{scene, scale, damping, factor});
      combine(r, -1.0f, r, x);
      const float limit = s.pcg_tolerance * s.pcg_tolerance * dot(r, r);
      float rz = precondition();
      combine(z, 0.0f, z, p);
      for (int i = 0; i < s.max_pcg_iterations && rz > 0; ++i) {
        const float curved = apply(p, damping, image);
        if (!(curved > 0)) break;
        ++iterations;
        combine(x, rz / curved, p, x);
        combine(r, -rz / curved, image, r);
        if (dot(r, r) <= limit) break;
        const float mixed = std::fabs(dot(r, z)), next = precondition();  // Powell's restart test
        combine(z, mixed > s.pcg_restart_threshold * next ? 0.0f : next / rz, p, p);
        rz = next;
      }
      project(1.0f, 1.0f, damping, x, step);
      run(cameras, RetractCameras{scene.cameras, scale, x, trial.cameras});
      run(chunks(3 * points), Combine{scene.position, step, 1.0f, trial.position, 3 * points});
      const Float2 next = objective(trial);
      const float gain = (cost.hi - next.hi) + (cost.lo - next.lo);
      if (std::fabs(gain) <= kObjectiveTolerance * cost.hi) stop = RBA_STOP_OBJECTIVE;
      if (gain > 0) {
        std::swap(scene, trial);
        cost = next, slope = differentiate();
        damping = std::max(damping * s.damping_decrease, kMinDamping);
        if (slope <= target) stop = RBA_STOP_GRADIENT;
      } else {
        damping *= s.damping_increase;
        if (damping > kMaxDamping) stop = RBA_STOP_DAMPING;
      }
    }
    load(result.cameras, scene.cameras, size);
    load(result.points, scene.position, 3 * points);
    result = {result.struct_size, stop, steps, iterations, applications, cost.hi, result.cameras, result.points};
  }

 private:
  Scene scene;
  int applications = 0;
  float *scale, *gradient, *point_square, *links, *terms;
  Float2 *curvature, *partial;

  float* floats(Size count) { return allocate<float>(count); }
  Float2 objective(const Scene& at) { return sum_terms(*this, LossTerm{at}, at.observations, partial); }
  float dot(const float* a, const float* b) { return sum_terms(*this, ProductTerm{a, b}, size, partial).hi; }
  void combine(const float* a, float factor, const float* b, float* out) {
    run(chunks(size), Combine{a, b, factor, out, size});
  }
  void gather(float sign, float factor, const float* x, float* out) {
    run(cameras, GatherCameras{scene, terms, x, sign, factor, out});
  }
  void project(float keep, float shift, float damping, const float* x, float* step = nullptr) {
    ++applications;
    run(points, ProjectLandmarks{scene, keep, shift, damping, x, scale, point_square, links, terms, curvature, step},
        kBlockFloats * scene.block_rows);
  }
  // Also updates the column scales.
  float differentiate() {
    std::vector<float> values(size + 3 * points);
    run(cameras, SumNormals<9>{scene, gradient, scale});
    run(points, SumNormals<3>{scene, gradient + size, point_square});
    load(values.data(), gradient, values.size());
    float high = 0.0f;
    for (float value : values) {
      check(std::isfinite(value), RBA_UNDEFINED_OBJECTIVE);
      high = std::max(high, std::fabs(value));
    }
    return high;
  }
};

// No exception crosses the ABI.
template <class Body>
int32_t guarded(Body body) noexcept {
  try {
    body();
    return RBA_OK;
  } catch (rba_status status) {
    return status;
  } catch (const std::bad_alloc&) {
    return RBA_OUT_OF_MEMORY;
  } catch (...) {
    return RBA_INTERNAL_ERROR;
  }
}

}

using namespace rba;

uint32_t rba_abi_version(void) { return RBA_ABI_VERSION; }
int32_t rba_backend_kind(void) { return Backend::kKind; }

int32_t rba_dot2(const float* x, const float* y, int32_t count, float* result) {
  return guarded([&] {
    check(x && y && result, RBA_NULL_POINTER);
    check(count > 0, RBA_INVALID_COUNT);
    check_finite(x, count);
    check_finite(y, count);
    Backend device;
    const ProductTerm term{device.store(x, count), device.store(y, count)};
    const Float2 sum = sum_terms(device, term, count, device.allocate<Float2>(chunks(count)));
    result[0] = sum.hi, result[1] = sum.lo;
  });
}

int32_t rba_evaluate(const rba_problem* problem, const rba_settings* settings, float* result) {
  return guarded([&] {
    check(result, RBA_NULL_POINTER);
    check_inputs(problem, settings);
    const Engine engine(*problem, *settings);
    result[0] = engine.cost.hi, result[1] = engine.slope;
  });
}

int32_t rba_marginalize_landmark(const float* jacobian, const float* attached, float* projected, int32_t rows,
                                 int32_t columns, int32_t block_rows) {
  return guarded([&] {
    check(jacobian && attached && projected, RBA_NULL_POINTER);
    check(rows >= 3 && rows <= 1000000 && columns > 0 && columns <= 1024, RBA_INVALID_COUNT);
    check_block_rows(block_rows);
    const int entries = rows * columns;
    check_finite(jacobian, 3 * rows);
    check_finite(attached, entries);
    Backend device;
    float* links = device.allocate<float>(kLink * Size(rows / block_rows + 1) * columns);
    const ProjectColumn program{device.store(jacobian, 3 * rows), device.store(attached, entries),
                                device.allocate<float>(entries), links, rows, columns, block_rows};
    device.run(columns, program, kBlockFloats * block_rows);
    device.load(projected, program.projected, entries);
  });
}

int32_t rba_apply_operator(const rba_problem* problem, const rba_settings* settings, const float* x, float* y,
                           float* curvature) {
  return guarded([&] {
    check(x && y && curvature, RBA_NULL_POINTER);
    check_inputs(problem, settings);
    check_finite(x, 9 * problem->camera_count);
    Engine engine(*problem, *settings);
    float* image = engine.allocate<float>(engine.size);
    *curvature = engine.apply(engine.store(x, engine.size), settings->initial_damping, image);
    engine.load(y, image, engine.size);
  });
}

int32_t rba_solve(const rba_problem* problem, const rba_settings* settings, rba_result* result) {
  return guarded([&] {
    check_struct(result);
    check(result->cameras && result->points, RBA_NULL_POINTER);
    check_inputs(problem, settings);
    Engine(*problem, *settings).solve(*result);
  });
}
