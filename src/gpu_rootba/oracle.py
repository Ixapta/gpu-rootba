"""Independent host FP64 oracle for objectives, Jacobians and Lie-group gradients.

It shares no numerical code with the FP32 reference or the native engine. The objective is
``F = 0.5 * sum_i rho(|r_i|^2)`` with ``r = projection - observed``. Camera tangent vectors
``[omega, v, f, k1, k2]`` act as ``T <- exp([omega, v]) * T``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import NamedTuple

import numpy as np

from gpu_rootba.problem_io import (
    Array,
    BundleProblem,
    angle_axis_from_quaternion,
    multiply_quaternions,
    quaternion_from_angle_axis,
    require,
)


class LossKind(StrEnum):
    L2 = "l2"
    HUBER = "huber"


class ObjectiveReport(NamedTuple):
    objective: float  # +inf where the projection is undefined (zero depth) or overflows
    residuals: Array  # (N, 2), unweighted
    losses: Array  # (N,) values of rho, before the factor one half


class GradientReport(NamedTuple):
    camera: Array  # (C, 9)
    point: Array  # (P, 3)
    inf_norm: float


class ReferenceSolution(NamedTuple):
    problem: BundleProblem
    objective: float
    gradient_inf_norm: float
    converged: bool  # small gradient, or no representable descent is left
    solver_label: str = "ixapta_internal_fp64_dense_lm"


def _cross_matrix(vectors: Array) -> Array:
    x, y, z = vectors.T
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(-1, 3, 3)


def _exponential(omega: Array) -> tuple[Array, Array]:
    """R and V with exp([omega, v]) = [R | V*v]; ``np.sinc`` is exact near zero angle."""
    angle = np.linalg.norm(omega, axis=1)[:, None, None]
    cross = _cross_matrix(omega)
    square = cross @ cross
    first = np.sinc(angle / np.pi)
    second = 0.5 * np.sinc(0.5 * angle / np.pi) ** 2
    # Cancellation is harmless here: ``square`` scales with angle^2.
    third = (1.0 - first) / np.maximum(angle**2, np.finfo(np.float64).tiny)
    identity = np.eye(3)
    return identity + first * cross + second * square, identity + second * cross + third * square


def _transform(matrices: Array, vectors: Array) -> Array:
    return np.einsum("nij,nj->ni", matrices, vectors)


def _project(problem: BundleProblem) -> tuple[Array, ...]:
    """R, P = R*X + t, p = -P.xy / P.z, |p|^2, 1 + k1*|p|^2 + k2*|p|^4 and the residual."""
    camera = problem.cameras[problem.camera_index]
    rotation = _exponential(problem.cameras[:, :3])[0][problem.camera_index]
    local = _transform(rotation, problem.points[problem.point_index]) + camera[:, 3:6]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        slope = -local[:, :2] / local[:, 2:]
        squared = np.sum(slope * slope, axis=1)
        radial = 1.0 + camera[:, 7] * squared + camera[:, 8] * squared**2
        residuals = (camera[:, 6] * radial)[:, None] * slope - problem.observations
    return rotation, local, slope, squared, radial, residuals


def _loss_and_weight(residuals: Array, loss: LossKind, delta: float) -> tuple[Array, Array]:
    """Return rho(s) and rho'(s) for s = |r|^2."""
    require(0.0 < delta < np.inf, "the Huber delta must be positive and finite")
    s = np.sum(residuals * residuals, axis=1)
    if LossKind(loss) is LossKind.L2:
        return s, np.ones_like(s)
    inside = s <= delta**2
    root = np.where(inside, delta, np.sqrt(s))
    return np.where(inside, s, 2.0 * delta * root - delta**2), delta / root


def evaluate_objective(
    problem: BundleProblem, loss: LossKind = LossKind.L2, huber_delta: float = 1.0
) -> ObjectiveReport:
    """Evaluate F(theta) with per-observation residuals and losses."""
    residuals = _project(problem)[-1]
    with np.errstate(invalid="ignore", over="ignore"):
        losses, _ = _loss_and_weight(residuals, loss, huber_delta)
        total = 0.5 * float(np.sum(losses))
    return ObjectiveReport(total if np.isfinite(total) else np.inf, residuals, losses)


def evaluate_jacobians(problem: BundleProblem) -> tuple[Array, Array, Array]:
    """Unweighted analytic camera (N, 2, 9) and point (N, 2, 3) Jacobians and residuals."""
    rotation, local, slope, squared, radial, residuals = _project(problem)
    require(np.isfinite(residuals).all(), "the projection is undefined at this state")
    focal, k1, k2 = problem.cameras[problem.camera_index, 6:].T
    slope_by_local = np.zeros((problem.observation_count, 2, 3))
    slope_by_local[:, 0, 0] = slope_by_local[:, 1, 1] = -1.0
    slope_by_local[:, :, 2] = -slope
    slope_by_local /= local[:, 2, None, None]
    curve = 2.0 * (k1 + 2.0 * k2 * squared)
    pixel_by_slope = radial[:, None, None] * np.eye(2)
    pixel_by_slope += curve[:, None, None] * slope[:, :, None] * slope[:, None, :]
    pixel_by_local = focal[:, None, None] * pixel_by_slope @ slope_by_local

    gains = np.stack([radial, focal * squared, focal * squared**2], axis=1)
    by_intrinsics = slope[:, :, None] * gains[:, None, :]
    by_rotation = -pixel_by_local @ _cross_matrix(local)
    by_camera = np.concatenate([by_rotation, pixel_by_local, by_intrinsics], axis=2)
    return by_camera, pixel_by_local @ rotation, residuals


def evaluate_normal_gradient(
    problem: BundleProblem, loss: LossKind = LossKind.L2, huber_delta: float = 1.0
) -> GradientReport:
    """The Lie-group gradient J^T W r of F, with robust weights W = rho'(|r|^2)."""
    by_camera, by_point, residuals = evaluate_jacobians(problem)
    _, weight = _loss_and_weight(residuals, loss, huber_delta)
    weighted = weight[:, None] * residuals
    camera, point = np.zeros_like(problem.cameras), np.zeros_like(problem.points)
    np.add.at(camera, problem.camera_index, _transform(by_camera.swapaxes(1, 2), weighted))
    np.add.at(point, problem.point_index, _transform(by_point.swapaxes(1, 2), weighted))
    return GradientReport(camera, point, float(max(abs(camera).max(), abs(point).max())))


def retract_state(problem: BundleProblem, camera_step: Array, point_step: Array) -> BundleProblem:
    """Apply ``T <- exp(xi) * T`` and additive steps for f, k1, k2 and the points."""
    omega, old = camera_step[:, :3], problem.cameras
    turn, shift = _exponential(omega)
    rotation = multiply_quaternions(
        quaternion_from_angle_axis(omega), quaternion_from_angle_axis(old[:, :3])
    )
    translation = _transform(turn, old[:, 3:6]) + _transform(shift, camera_step[:, 3:6])
    intrinsics = old[:, 6:] + camera_step[:, 6:]
    cameras = np.hstack([angle_axis_from_quaternion(rotation), translation, intrinsics])
    return problem.with_state(cameras, problem.points + point_step)


def dense_weighted_system(
    problem: BundleProblem, loss: LossKind = LossKind.L2, huber_delta: float = 1.0
) -> tuple[Array, Array]:
    """Dense sqrt(W)*J of shape (2N, 9C + 3P), cameras first, and sqrt(W)*r."""
    by_camera, by_point, residuals = evaluate_jacobians(problem)
    _, weight = _loss_and_weight(residuals, loss, huber_delta)
    root = np.sqrt(weight)[:, None]
    count, split = problem.observation_count, problem.cameras.size
    dense = np.zeros((count, split + problem.points.size, 2))
    rows = np.arange(count)[:, None]
    camera_columns = 9 * problem.camera_index[:, None] + np.arange(9)
    point_columns = split + 3 * problem.point_index[:, None] + np.arange(3)
    dense[rows, camera_columns] = root[:, :, None] * by_camera.swapaxes(1, 2)
    dense[rows, point_columns] = root[:, :, None] * by_point.swapaxes(1, 2)
    return dense.swapaxes(1, 2).reshape(2 * count, -1), (root * residuals).ravel()


def solve_reference_fp64(
    problem: BundleProblem, loss: LossKind = LossKind.L2, huber_delta: float = 1.0
) -> ReferenceSolution:
    """Dense FP64 Levenberg-Marquardt: an internal test reference, not an external solver."""
    objective = evaluate_objective(problem, loss, huber_delta).objective
    require(np.isfinite(objective), "the initial objective is not finite")
    state, damping, iteration, system = problem, 1e-3, 0, None
    start = norm = evaluate_normal_gradient(state, loss, huber_delta).inf_norm
    converged = start == 0.0
    while not converged and iteration < 300:
        iteration += 1
        if system is None:
            jacobian, residual = dense_weighted_system(state, loss, huber_delta)
            scale = np.linalg.norm(jacobian, axis=0)
            scale = np.where(scale > 0.0, scale, 1.0)
            jacobian /= scale
            system = jacobian.T @ jacobian, jacobian.T @ residual
        step = np.linalg.solve(system[0] + damping * np.eye(scale.size), -system[1]) / scale
        camera_step, point_step = np.split(step, [problem.cameras.size])
        camera_step, point_step = camera_step.reshape(-1, 9), point_step.reshape(-1, 3)
        trial = np.inf
        if np.isfinite(step).all() and (state.cameras + camera_step)[:, 6].min() > 0.0:
            candidate = retract_state(state, camera_step, point_step)
            trial = evaluate_objective(candidate, loss, huber_delta).objective
        if trial < objective:
            stationary = objective - trial <= 1e-15 * objective
            state, objective, system = candidate, trial, None
            damping = max(damping / 5.0, 1e-10)
            norm = evaluate_normal_gradient(state, loss, huber_delta).inf_norm
        else:
            damping *= 4.0
            stationary = damping > 1e12
        converged = stationary or norm <= 1e-10 * start
    return ReferenceSolution(state, objective, norm, converged)
