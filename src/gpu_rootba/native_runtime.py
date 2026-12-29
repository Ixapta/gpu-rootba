"""ctypes bridge to the native engine. Importing this module loads no library."""

import ctypes
from dataclasses import astuple, dataclass, fields
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import NamedTuple

import numpy as np

from gpu_rootba.oracle import LossKind, evaluate_normal_gradient, evaluate_objective
from gpu_rootba.problem_io import (
    Array,
    BundleProblem,
    quaternion_from_angle_axis,
    require,
)
from gpu_rootba.reference_fp32 import PreconditionerKind

ABI_VERSION = 1
_INT, _FLOAT = ctypes.c_int32, ctypes.c_float
_POINTER = ctypes.POINTER
_INTS, _FLOATS = _POINTER(_INT), _POINTER(_FLOAT)

# Enum members and SolverSettings fields follow the order in rootba_abi.h.
# HOST is a correctness fallback; its timings say nothing about a GPU.
BackendKind = StrEnum("BackendKind", "HOST CUDA")
StopReason = StrEnum("StopReason", "GRADIENT OBJECTIVE DAMPING LIMIT")
NativeStatus = IntEnum(
    "NativeStatus",
    "OK NULL_POINTER STRUCT_SIZE INVALID_COUNT INDEX_OUT_OF_RANGE NON_FINITE_INPUT "
    "UNSUPPORTED_SETTING UNDEFINED_OBJECTIVE OUT_OF_MEMORY DEVICE_UNAVAILABLE DEVICE_LAUNCH "
    "DEVICE_SYNC INTERNAL_ERROR",
    start=0,
)


@dataclass(frozen=True)
class SolverSettings:
    loss: LossKind = LossKind.L2
    preconditioner: PreconditionerKind = PreconditionerKind.BLOCK_JACOBI
    power_order: int = 0
    qr_block_rows: int = 32
    max_lm_steps: int = 60
    max_pcg_iterations: int = 500
    huber_delta: float = 1.0
    initial_damping: float = 1e-3
    damping_decrease: float = 0.2
    damping_increase: float = 4.0
    pcg_tolerance: float = 1e-2
    pcg_restart_threshold: float = 0.5


class _Sized(ctypes.Structure):
    def __init__(self, *values: object) -> None:
        super().__init__(ctypes.sizeof(self), *values)


def _struct(name: str, *groups: tuple[type, str]) -> type[_Sized]:
    members = [(member, kind) for kind, names in groups for member in names.split()]
    return type(name, (_Sized,), {"_fields_": [("struct_size", ctypes.c_uint32), *members]})


_NAMES = [item.name for item in fields(SolverSettings)]
ProblemStruct = _struct(
    "ProblemStruct",
    (_INT, "camera_count point_count observation_count"),
    (_FLOATS, "cameras points observations"),
    (_INTS, "camera_index point_index"),
)
SettingsStruct = _struct(
    "SettingsStruct", (_INT, " ".join(_NAMES[:6])), (_FLOAT, " ".join(_NAMES[6:]))
)
_COUNTERS = "lm_steps pcg_iterations operator_applications"
ResultStruct = _struct(
    "ResultStruct",
    (_INT, f"stop_reason {_COUNTERS}"),
    (_FLOAT, "objective"),
    (_FLOATS, "cameras points"),
)
_INPUTS = [_POINTER(ProblemStruct), _POINTER(SettingsStruct)]
_SIGNATURES = {
    "rba_backend_kind": [],
    "rba_dot2": [_FLOATS, _FLOATS, _INT, _FLOATS],
    "rba_evaluate": [*_INPUTS, _FLOATS],
    "rba_marginalize_landmark": [_FLOATS] * 3 + [_INT] * 3,
    "rba_apply_operator": [*_INPUTS, _FLOATS, _FLOATS, _FLOATS],
    "rba_solve": [*_INPUTS, _POINTER(ResultStruct)],
}


class NativeEngine(NamedTuple):
    library: ctypes.CDLL
    backend: BackendKind


def load_native_engine(path: Path) -> NativeEngine:
    require(path.is_file(), f"no native library at {path}")
    library = ctypes.CDLL(str(path.resolve()))
    version = library.rba_abi_version()
    require(version == ABI_VERSION, f"ABI version {version} instead of {ABI_VERSION}")
    for name, arguments in _SIGNATURES.items():
        function = getattr(library, name)
        function.argtypes, function.restype = arguments, _INT
    return NativeEngine(library, tuple(BackendKind)[library.rba_backend_kind()])


def float_pointer(array: Array) -> object:
    require(array.dtype == np.float32 and array.flags.c_contiguous, "expected packed FP32 data")
    return array.ctypes.data_as(_FLOATS)


def pack_problem(problem: BundleProblem) -> ProblemStruct:
    state = problem.cameras, problem.points, problem.observations
    reals = [array.astype(np.float32) for array in state]
    indices = [array.astype(np.int32) for array in (problem.camera_index, problem.point_index)]
    counts = problem.camera_count, problem.point_count, problem.observation_count
    pointers = [array.ctypes.data_as(_INTS) for array in indices]
    packed = ProblemStruct(*counts, *map(float_pointer, reals), *pointers)
    packed.arrays = reals, indices  # keeps them alive
    return packed


def pack_settings(settings: SolverSettings) -> SettingsStruct:
    # ctypes would silently wrap an integer.
    loss, preconditioner, *rest = astuple(settings)
    require(all(abs(value) < 2**31 for value in rest[:4]), "integer setting out of range")
    kinds = tuple(LossKind).index(loss), tuple(PreconditionerKind).index(preconditioner)
    return SettingsStruct(*kinds, *rest)


def _rotate(cameras: Array, vector: Array) -> Array:
    real, axis = np.split(quaternion_from_angle_axis(cameras[:, :3]), [1], axis=1)
    return vector + 2.0 * np.cross(axis, np.cross(axis, vector) + real * vector)


class NativeSolution(NamedTuple):
    problem: BundleProblem  # the final state in the original frame
    objective: float  # by the FP64 oracle, as is the gradient
    gradient_inf_norm: float
    backend: BackendKind
    stop_reason: StopReason
    lm_steps: int
    pcg_iterations: int
    operator_applications: int


def solve_bundle_native(
    problem: BundleProblem, settings: SolverSettings, engine: NativeEngine
) -> NativeSolution:
    # In FP64, X -> scale * (X - centre) keeps the residuals.
    centre = np.median(problem.points, axis=0)
    spread = float(np.median(np.linalg.norm(problem.points - centre, axis=1)))
    scale = 1.0 / (spread or 1.0)
    local = problem.cameras.copy()
    local[:, 3:6] = scale * (local[:, 3:6] + _rotate(local, centre))
    packed = pack_problem(problem.with_state(local, scale * (problem.points - centre)))
    state = list(map(np.empty_like, packed.arrays[0][:2]))
    result = ResultStruct(0, 0, 0, 0, 0.0, *map(float_pointer, state))
    status = NativeStatus(engine.library.rba_solve(packed, pack_settings(settings), result))
    require(status is NativeStatus.OK, f"native solve failed: {status.name}")

    local, points = (array.astype(np.float64) for array in state)
    local[:, 3:6] = local[:, 3:6] / scale - _rotate(local, centre)
    final = problem.with_state(local, points / scale + centre)
    robust = settings.loss, settings.huber_delta
    objective = evaluate_objective(final, *robust).objective
    gradient = evaluate_normal_gradient(final, *robust).inf_norm
    counters = [getattr(result, name) for name in _COUNTERS.split()]
    stop = tuple(StopReason)[result.stop_reason]
    return NativeSolution(final, objective, gradient, engine.backend, stop, *counters)
