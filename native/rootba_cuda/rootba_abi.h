/* C ABI version 1. Cameras are rows [angle_axis(3), translation(3), f, k1, k2] in the BAL convention;
 * matrices are row-major. Functions return an rba_status and write output only if it is RBA_OK. */
#pragma once

#include <stdint.h>

#define RBA_ABI_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif
#pragma GCC visibility push(default)

enum rba_status {
  RBA_OK, RBA_NULL_POINTER, RBA_STRUCT_SIZE, RBA_INVALID_COUNT, RBA_INDEX_OUT_OF_RANGE, RBA_NON_FINITE_INPUT,
  RBA_UNSUPPORTED_SETTING, RBA_UNDEFINED_OBJECTIVE, RBA_OUT_OF_MEMORY, RBA_DEVICE_UNAVAILABLE, RBA_DEVICE_LAUNCH,
  RBA_DEVICE_SYNC, RBA_INTERNAL_ERROR
};
enum rba_backend { RBA_BACKEND_HOST, RBA_BACKEND_CUDA };
enum rba_loss { RBA_LOSS_L2, RBA_LOSS_HUBER };
enum rba_preconditioner { RBA_BLOCK_JACOBI, RBA_POWER_SERIES };
enum rba_stop { RBA_STOP_GRADIENT, RBA_STOP_OBJECTIVE, RBA_STOP_DAMPING, RBA_STOP_LIMIT };

typedef struct rba_problem {
  uint32_t struct_size;
  int32_t camera_count, point_count, observation_count;
  const float *cameras, *points, *observations; /* 9*C, 3*P, 2*N */
  const int32_t *camera_index, *point_index;    /* N each, in any order */
} rba_problem;

typedef struct rba_settings {
  uint32_t struct_size;
  int32_t loss, preconditioner;
  int32_t power_order, qr_block_rows; /* 0 to 16; even, 8 to 128 */
  int32_t max_lm_steps, max_pcg_iterations;
  float huber_delta, initial_damping, damping_decrease, damping_increase;
  float pcg_tolerance, pcg_restart_threshold; /* |r| / |r_0| and |r_new.z_old| / r_new.z_new */
} rba_settings;

typedef struct rba_result {
  uint32_t struct_size;
  int32_t stop_reason, lm_steps, pcg_iterations, operator_applications;
  float objective;
  float *cameras, *points; /* 9*C, 3*P */
} rba_result;

uint32_t rba_abi_version(void);
int32_t rba_backend_kind(void);
/* x.y = result[0] + result[1] */
int32_t rba_dot2(const float *x, const float *y, int32_t count, float *result);
/* result = {objective, |J^T r|_inf} */
int32_t rba_evaluate(const rba_problem *, const rba_settings *, float *result);
/* projected = (I - Q1*Q1^T) * attached; the point Jacobian, rows x 3, has full rank. */
int32_t rba_marginalize_landmark(const float *jacobian, const float *attached, float *projected, int32_t rows,
                                 int32_t columns, int32_t block_rows);
/* y = (S Jp^T (I - Q1*Q1^T) Jp S + damping) * x and curvature = x.y; Jp*S has columns of unit norm and
 * the damping of the landmarks is initial_damping * diag(Jl^T Jl). */
int32_t rba_apply_operator(const rba_problem *, const rba_settings *, const float *x, float *y, float *curvature);
int32_t rba_solve(const rba_problem *, const rba_settings *, rba_result *);

#pragma GCC visibility pop
#ifdef __cplusplus
}
#endif
