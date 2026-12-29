/* Extended C ABI version 2 (100% backward compatible with ABI v1 in rootba_abi.h).
 * Adds FP64 boundary ingestion (split internally into Float2 hi+lo pairs with ZERO .f64 PTX)
 * and diagnostic telemetry (bad_obs, jac_masked, used_dense_schur, setup_ms, solve_ms, peak_vram_bytes). */
#pragma once

#include "rootba_abi.h"

#ifdef __cplusplus
extern "C" {
#endif
#pragma GCC visibility push(default)

typedef struct rba_problem_f64 {
  uint32_t struct_size;
  int32_t camera_count, point_count, observation_count;
  const double *cameras, *points, *observations; /* 9*C, 3*P, 2*N */
  const int32_t *camera_index, *point_index;     /* N each */
} rba_problem_f64;

typedef struct rba_result_f64 {
  uint32_t struct_size;
  int32_t stop_reason, lm_steps, pcg_iterations, operator_applications;
  int32_t bad_obs, jac_masked, used_dense_schur;
  double objective;
  double setup_ms, solve_ms;
  uint64_t peak_vram_bytes;
  double *cameras, *points; /* 9*C, 3*P */
} rba_result_f64;

int32_t rba_evaluate_f64(const rba_problem_f64 *, const rba_settings *, double *result);
int32_t rba_solve_f64(const rba_problem_f64 *, const rba_settings *, rba_result_f64 *);
int32_t rba_compare_dense_implicit(const rba_problem_f64 *, const rba_settings *, const float *x, double *rel_err);

#pragma GCC visibility pop
#ifdef __cplusplus
}
#endif
