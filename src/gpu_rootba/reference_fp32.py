"""Pure-FP32 reference for landmark QR marginalization and power-series PCG.

Every working array is ``np.float32``; other inputs are rejected, not converted. ``Jl^T Jl``
is never formed, so the error scales with kappa(Jl) and not with its square.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, auto
from typing import NamedTuple

import numpy as np

from gpu_rootba.problem_io import Array, require

F32 = np.float32
_SPLITTER = F32(4097.0)  # Veltkamp constant 2^12 + 1 for a 24-bit significand
_ZERO = F32(0.0)


class PreconditionerKind(StrEnum):
    BLOCK_JACOBI = auto()
    POWER_SERIES = auto()


class Float2(NamedTuple):
    """Unevaluated sum of two FP32 numbers with ``hi = fl(hi + lo)``."""

    hi: np.float32
    lo: np.float32


class LandmarkMarginal(NamedTuple):
    """Nullspace rows B and r of one landmark, then the three rows filled by damping.
    ``B^T B`` is the reduced camera matrix and ``B^T r`` its gradient.
    """

    camera_block: Array
    residual: Array


def _require_f32(array: Array, shape: tuple[int, ...]) -> None:
    valid = array.dtype == F32 and array.shape == shape and np.isfinite(array).all()
    require(valid, f"expected a finite np.float32 array of shape {shape}")


@dataclass(frozen=True, eq=False)
class LinearizedBlocks:
    """FP32 linearization, already multiplied by the square root of any robust weight."""

    camera_jacobian: Array  # (N, 2, 9)
    point_jacobian: Array  # (N, 2, 3)
    residual: Array  # (N, 2)
    camera_index: Array
    point_index: Array
    camera_count: int
    point_count: int

    def __post_init__(self) -> None:
        count = len(self.residual)
        _require_f32(self.camera_jacobian, (count, 2, 9))
        _require_f32(self.point_jacobian, (count, 2, 3))
        _require_f32(self.residual, (count, 2))
        pairs = np.stack([self.camera_index, self.point_index])
        bounds = [self.camera_count], [self.point_count]
        inside = pairs.shape == (2, count) and ((pairs >= 0) & (pairs < bounds)).all()
        require(inside, "malformed or out-of-range indices")


class PcgResult(NamedTuple):
    camera_step: Array  # (C, 9)
    point_step: Array  # (P, 3)
    iterations: int
    converged: bool  # False at the iteration limit or if a curvature is not positive


def _two_sum(a: np.float32, b: np.float32) -> tuple[np.float32, np.float32]:
    total = a + b
    shifted = total - a
    return total, (a - (total - shifted)) + (b - shifted)


def _split(a: Array) -> tuple[Array, Array]:
    scaled = _SPLITTER * a
    high = scaled - (scaled - a)
    return high, a - high


def _two_prod(a: Array, b: Array) -> tuple[Array, Array]:
    product = a * b
    (a_high, a_low), (b_high, b_low) = _split(a), _split(b)
    error = ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + a_low * b_low
    return product, error


def compensated_dot(x: Array, y: Array) -> Float2:
    """Ogita-Rump-Oishi Dot2. Barring underflow and overflow, with u = 2^-24,
    ``|hi - x.y| <= u*|x.y| + gamma_n^2 * |x|.|y|``.
    """
    _require_f32(x, (x.size,))
    _require_f32(y, (x.size,))
    total, correction = _ZERO, _ZERO
    for product, error in zip(*_two_prod(x, y), strict=True):
        total, rounding = _two_sum(total, product)
        correction = correction + (rounding + error)
    return Float2(*_two_sum(total, correction))


def _damped_qr(landmark: Array, attached: Array, root_damping: Array) -> tuple[Array, ...]:
    """QR of ``[landmark; diag(root_damping)]`` applied to ``[attached; 0]``.
    Returns the 3x3 triangle, the three range rows and the remaining rows.
    """
    rows = len(landmark)
    block = np.zeros((max(rows, 3), 3 + attached.shape[1]), dtype=F32)
    block[:rows, :3], block[:rows, 3:] = landmark, attached
    for column in range(3):  # Householder reflections for the landmark rows
        largest = np.abs(block[column:, column]).max()
        if largest > _ZERO:
            reflector = block[column:, column] / largest
            reflector[0] += np.copysign(np.sqrt(reflector @ reflector), reflector[0])
            factor = F32(2.0) / (reflector @ reflector)
            trailing = block[column:, column:]
            trailing -= np.outer(factor * reflector, reflector @ trailing)
            block[column + 1 :, column] = _ZERO

    fill = np.zeros((3, block.shape[1]), dtype=F32)
    fill[:, :3] = np.diag(root_damping)
    for row in range(3):  # Givens rotations for the damping rows
        for column in range(row, 3):
            radius = np.hypot(block[column, column], fill[row, column])
            if radius > _ZERO:
                cosine, sine = block[column, column] / radius, fill[row, column] / radius
                upper = cosine * block[column] + sine * fill[row]
                fill[row] = cosine * fill[row] - sine * block[column]
                block[column] = upper
                fill[row, column] = _ZERO
    diagonal = np.abs(np.diagonal(block)[:3])
    full_rank = diagonal.min() > F32(2.0**-24) * diagonal.max()
    require(full_rank, "rank-deficient landmark block")
    return block[:3, :3], block[:3, 3:], np.concatenate([block[3:, 3:], fill[:, 3:]])


def _damping(values: Array | float, shape: tuple[int, ...]) -> Array:
    damping = np.broadcast_to(np.asarray(values, dtype=F32), shape)
    require(np.isfinite(damping).all() and (damping >= _ZERO).all(), "damping must be >= 0")
    return damping


def marginalize_landmark_qr(
    landmark_jacobian: Array, camera_jacobian: Array, residual: Array, damping: Array | float = 0.0
) -> LandmarkMarginal:
    """Eliminate one landmark from its 2n residual rows by a damped QR.

    ``damping`` is the additive diagonal (scalar or three values) of the normal equations.
    """
    rows = residual.size
    require(rows >= 2 and rows % 2 == 0, "a landmark block needs 2n residual rows")
    _require_f32(landmark_jacobian, (rows, 3))
    _require_f32(camera_jacobian, (rows, camera_jacobian.shape[-1]))
    _require_f32(residual, (rows,))
    attached = np.concatenate([camera_jacobian, residual[:, None]], axis=1)
    projected = _damped_qr(landmark_jacobian, attached, np.sqrt(_damping(damping, (3,))))[2]
    return LandmarkMarginal(projected[:, :-1], projected[:, -1])


def _transform(matrices: Array, vectors: Array) -> Array:
    return np.einsum("nij,nj->ni", matrices, vectors)


def _gather(index: Array, values: Array, count: int) -> Array:
    """Sum the rows of ``values`` that share an index."""
    result = np.zeros((count, *values.shape[1:]), dtype=F32)
    np.add.at(result, index, values)
    return result


class _ReducedSystem:
    """Column-scaled matrix-free operator Jp^T (I - Q1*Q1^T) Jp + D of the cameras."""

    def __init__(self, blocks: LinearizedBlocks, camera: Array, landmark: Array) -> None:
        self.views, self.cameras = blocks.camera_index, blocks.camera_count
        self.tracks, self.points = blocks.point_index, blocks.point_count
        squares = np.sum(blocks.camera_jacobian**2, axis=1)
        diagonal = camera + _gather(self.views, squares, self.cameras)
        require((diagonal > _ZERO).all(), "unconstrained camera parameter")
        self.scale = F32(1.0) / np.sqrt(diagonal)
        self.jacobian = blocks.camera_jacobian * self.scale[self.views][:, None, :]
        self.damping = camera * self.scale**2

        # The damped range basis Q1, restricted to the residual rows, per landmark.
        self.basis = np.empty((len(blocks.residual), 2, 3), dtype=F32)
        self.triangles = np.empty((self.points, 3, 3), dtype=F32)
        for point, root in enumerate(np.sqrt(landmark)):
            rows = np.flatnonzero(self.tracks == point)
            require(rows.size > 0, "a landmark has no observation")
            identity = np.eye(2 * rows.size, dtype=F32)
            jacobian = blocks.point_jacobian[rows].reshape(-1, 3)
            self.triangles[point], upper, _ = _damped_qr(jacobian, identity, root)
            self.basis[rows] = upper.T.reshape(-1, 2, 3)
        identity = np.eye(2, dtype=F32)
        projector = identity - self.basis @ self.basis.swapaxes(1, 2)
        self.hessian_inverse = self._inverse_blocks(identity)
        self.reduced_inverse = self._inverse_blocks(projector)

    def _inverse_blocks(self, middle: Array) -> Array:
        """Inverses of the damped camera blocks sum(J^T * middle * J) + D."""
        products = self.jacobian.swapaxes(1, 2) @ middle @ self.jacobian
        damping = self.damping[:, :, None] * np.eye(9, dtype=F32)
        return np.linalg.inv(_gather(self.views, products, self.cameras) + damping)

    def range_coordinates(self, rows: Array) -> Array:
        """Q1^T applied to one 2-vector per observation, giving (P, 3)."""
        return _gather(self.tracks, _transform(self.basis.swapaxes(1, 2), rows), self.points)

    def range_part(self, rows: Array) -> Array:
        return _transform(self.basis, self.range_coordinates(rows)[self.tracks])

    def forward(self, x: Array) -> Array:
        return _transform(self.jacobian, x[self.views])

    def adjoint(self, rows: Array) -> Array:
        return _gather(self.views, _transform(self.jacobian.swapaxes(1, 2), rows), self.cameras)

    def apply(self, x: Array) -> Array:
        rows = self.forward(x)
        return self.adjoint(rows - self.range_part(rows)) + self.damping * x

    def precondition(self, r: Array, kind: PreconditionerKind, order: int) -> Array:
        """Block-Jacobi, or sum_{i<=order} (U^-1 W)^i U^-1 with the damped camera Hessian U
        and W = Jp^T Q1 Q1^T Jp; its spectral radius is below one.
        """
        if kind is PreconditionerKind.BLOCK_JACOBI:
            return _transform(self.reduced_inverse, r)
        total = first = _transform(self.hessian_inverse, r)
        for _ in range(order):
            coupled = self.adjoint(self.range_part(self.forward(total)))
            total = first + _transform(self.hessian_inverse, coupled)
        return total


def _dot(a: Array, b: Array) -> np.float32:
    return compensated_dot(a.ravel(), b.ravel()).hi


def solve_power_pcg(
    blocks: LinearizedBlocks,
    camera_damping: Array | float,
    landmark_damping: Array | float,
    preconditioner: PreconditionerKind = PreconditionerKind.POWER_SERIES,
    power_order: int = 4,
    tolerance: float = 1e-6,
    max_iterations: int = 200,
) -> PcgResult:
    """Solve the damped normal equations by PCG on the reduced camera system.

    The dampings are additive diagonals, broadcast to (C, 9) and (P, 3); ``tolerance``
    bounds the relative residual norm.
    """
    kind = PreconditionerKind(preconditioner)
    require(power_order >= 0 and max_iterations > 0, "invalid PCG limits")
    require(0.0 < tolerance < 1.0, "the PCG tolerance must be in (0, 1)")
    camera = _damping(camera_damping, (blocks.camera_count, 9))
    landmark = _damping(landmark_damping, (blocks.point_count, 3))
    system = _ReducedSystem(blocks, camera, landmark)
    rhs = -system.adjoint(blocks.residual - system.range_part(blocks.residual))
    rhs_square = _dot(rhs, rhs)
    limit = F32(tolerance) ** 2 * rhs_square
    x, r = np.zeros_like(rhs), rhs
    p = z = system.precondition(r, kind, power_order)
    rz = _dot(r, z)
    iterations, converged = 0, bool(rhs_square == _ZERO)
    while not converged and iterations < max_iterations:
        image = system.apply(p)
        curvature = _dot(p, image)
        if not (curvature > _ZERO and rz > _ZERO):
            break
        iterations += 1
        alpha = rz / curvature
        x, r = x + alpha * p, r - alpha * image
        converged = bool(_dot(r, r) <= limit)
        z = system.precondition(r, kind, power_order)
        previous, rz = rz, _dot(r, z)
        p = z + (rz / previous) * p

    target = -system.range_coordinates(blocks.residual + system.forward(x))
    point_step = np.linalg.solve(system.triangles, target[:, :, None])[:, :, 0]
    return PcgResult(x * system.scale, point_step, iterations, converged)
