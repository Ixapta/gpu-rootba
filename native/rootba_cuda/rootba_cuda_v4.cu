// Pure-FP32 CUDA RootBA v4 Engine (Float2 state, sm_86+)
// - ABI v1 (float*) + ABI v2 (double* boundary -> Float2 hi+lo internal state, ZERO .f64 PTX!)
// - Zero stack frame, zero spill stores/loads across ALL kernels on sm_86
// - Full ~46-bit Float2 state, rotations R_cam, projection, residuals, Huber/L2 loss, and retraction
// - Overflow-proof Blue norms, column-prescaled MGS2 QR, LossSum bad-counter + Linearize |J|>1e18 mask
// - Hybrid Explicit Dense Schur S + K=8 batched dense GEMV PCG for C <= 512 (zero float atomics,
//   bit-deterministic pre-built pair CSR, implicit residual verification + fallback)
// - Matrix-free chunked implicit path for C > 512 (Ladybug-1723, Venice-1778 5M obs!)
#include "rootba_v4_float2.cuh"
#include "rootba_v4_kernels_lin.cuh"
#include "rootba_v4_kernels_pcg.cuh"
#include "rootba_v4_device.cuh"
#include "rootba_v4_driver.cuh"

using namespace rba;

uint32_t rba_abi_version(void) { return RBA_ABI_VERSION; }
int32_t rba_backend_kind(void) { return RBA_BACKEND_CUDA; }

int32_t rba_dot2(const float* x, const float* y, int32_t count, float* result) {
  return guarded([&] {
    check(x && y && result, RBA_NULL_POINTER);
    check(count > 0, RBA_INVALID_COUNT);
    check_finite_host(x, count);
    check_finite_host(y, count);
    CudaPool dev;
    const float* dx = dev.store(x, count);
    const float* dy = dev.store(y, count);
    const int chunks = ceil_div(count, kChunk);
    Float2* partial = dev.allocate<Float2>(chunks);
    dev.launch(ceil_div(chunks, 4), 128, Dot2Chunks{dx, dy, count, partial});
    dev.launch(1, 32, ReduceFloat2Final{partial, chunks, dev.d_f2_mapped()});
    dev.sync();
    result[0] = dev.h_f2()->hi;
    result[1] = dev.h_f2()->lo;
  });
}

int32_t rba_evaluate(const rba_problem* problem, const rba_settings* settings, float* result) {
  return guarded([&] {
    check(result, RBA_NULL_POINTER);
    check_inputs_common(problem, settings);
    const Engine engine(problem->camera_count, problem->point_count, problem->observation_count, problem->cameras,
                        problem->points, problem->observations, problem->camera_index, problem->point_index, *settings,
                        false);
    result[0] = static_cast<float>(merge_f2(engine.cost));
    result[1] = engine.slope;
  });
}

int32_t rba_evaluate_f64(const rba_problem_f64* problem, const rba_settings* settings, double* result) {
  return guarded([&] {
    check(result, RBA_NULL_POINTER);
    check_inputs_common(problem, settings);
    const Engine engine(problem->camera_count, problem->point_count, problem->observation_count, problem->cameras,
                        problem->points, problem->observations, problem->camera_index, problem->point_index, *settings,
                        false);
    result[0] = merge_f2(engine.cost);
    result[1] = static_cast<double>(engine.slope);
  });
}

int32_t rba_marginalize_landmark(const float* jacobian, const float* attached, float* projected, int32_t rows,
                                 int32_t columns, int32_t block_rows) {
  return guarded([&] {
    check(jacobian && attached && projected, RBA_NULL_POINTER);
    check(rows >= 3 && rows <= 1000000 && columns > 0 && columns <= 1024, RBA_INVALID_COUNT);
    check_block_rows(block_rows);
    const Size entries = Size(rows) * Size(columns);
    check_finite_host(jacobian, 3 * Size(rows));
    check_finite_host(attached, entries);
    CudaPool dev;
    const float* d_jac = dev.store(jacobian, 3 * Size(rows));
    const float* d_att = dev.store(attached, entries);
    float* d_q = dev.allocate<float>(3 * Size(rows));
    float* d_out = dev.allocate<float>(entries);
    dev.launch(1, 32, FactorSingleMatrix{d_jac, d_q, rows});
    dev.launch(columns, 32, ProjectColumns{d_q, d_att, d_out, rows, columns});
    dev.load(projected, d_out, entries);
  });
}

int32_t rba_apply_operator(const rba_problem* problem, const rba_settings* settings, const float* x, float* y,
                           float* curvature) {
  return guarded([&] {
    check(x && y && curvature, RBA_NULL_POINTER);
    check_inputs_common(problem, settings);
    check_finite_host(x, 9 * Size(problem->camera_count));
    Engine engine(problem->camera_count, problem->point_count, problem->observation_count, problem->cameras,
                  problem->points, problem->observations, problem->camera_index, problem->point_index, *settings,
                  false);
    const float* dx = engine.store(x, engine.size);
    float* dy = engine.allocate<float>(engine.size);
    *curvature = engine.apply_operator_abi(dx, settings->initial_damping, dy);
    engine.load(y, dy, engine.size);
  });
}

int32_t rba_compare_dense_implicit(const rba_problem_f64* problem, const rba_settings* settings, const float* x,
                                   double* rel_err) {
  return guarded([&] {
    check(x && rel_err, RBA_NULL_POINTER);
    check_inputs_common(problem, settings);
    check_finite_host(x, 9 * Size(problem->camera_count));
    Engine engine(problem->camera_count, problem->point_count, problem->observation_count, problem->cameras,
                  problem->points, problem->observations, problem->camera_index, problem->point_index, *settings, true);
    check(engine.use_dense_schur, RBA_UNSUPPORTED_SETTING);
    const float* dx = engine.store(x, engine.size);
    *rel_err = engine.compare_dense_vs_implicit(dx, settings->initial_damping);
  });
}

int32_t rba_solve(const rba_problem* problem, const rba_settings* settings, rba_result* result) {
  return guarded([&] {
    check_struct(result);
    check(result->cameras && result->points, RBA_NULL_POINTER);
    check_inputs_common(problem, settings);
    Engine engine(problem->camera_count, problem->point_count, problem->observation_count, problem->cameras,
                  problem->points, problem->observations, problem->camera_index, problem->point_index, *settings, true);
    double obj = 0.0, solve_ms = 0.0;
    engine.solve_common(result->stop_reason, result->lm_steps, result->pcg_iterations, result->operator_applications,
                        obj, solve_ms, result->cameras, result->points);
    result->objective = static_cast<float>(obj);
  });
}

int32_t rba_solve_f64(const rba_problem_f64* problem, const rba_settings* settings, rba_result_f64* result) {
  return guarded([&] {
    check_struct(result);
    check(result->cameras && result->points, RBA_NULL_POINTER);
    check_inputs_common(problem, settings);
    Engine engine(problem->camera_count, problem->point_count, problem->observation_count, problem->cameras,
                  problem->points, problem->observations, problem->camera_index, problem->point_index, *settings, true);
    engine.solve_common(result->stop_reason, result->lm_steps, result->pcg_iterations, result->operator_applications,
                        result->objective, result->solve_ms, result->cameras, result->points);
    result->bad_obs = engine.last_bad_obs;
    result->jac_masked = engine.last_jac_masked;
    result->used_dense_schur = engine.use_dense_schur ? 1 : 0;
    result->setup_ms = engine.setup_ms;
    result->peak_vram_bytes = engine.peak_vram_bytes();
  });
}
