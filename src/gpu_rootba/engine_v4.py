"""FP64 bridge to ABI v2, which extends version 1 by name, and a sanitizer for raw BAL text."""

import ctypes
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from gpu_rootba.native_build import (
    CUDA_ARCHITECTURES,
    SOURCE_DIRECTORY,
    BuildConfig,
    BuildTarget,
    _run,
    assemble_compile_command,
)
from gpu_rootba.native_runtime import (
    ABI_VERSION,
    BackendKind,
    NativeEngine,
    NativeStatus,
    SettingsStruct,
    SolverSettings,
    StopReason,
    _rotate,
    _struct,
    float_pointer,
    pack_settings,
)
from gpu_rootba.oracle import evaluate_normal_gradient, evaluate_objective
from gpu_rootba.problem_io import Array, BundleProblem, parse_bal_text, require

MAX_FOCAL_LENGTH = 1e6  # pixels


class SanitizeMode(StrEnum):
    STRICT = "strict"
    FILTER_INVALID_CAMERAS = "filter_invalid_cameras"


@dataclass(frozen=True)
class SanitizationReport:
    mode: SanitizeMode
    dropped_cameras: int = 0
    dropped_observations: int = 0
    dropped_points: int = 0


def sanitize_bal_text(
    text: str, mode: SanitizeMode = SanitizeMode.STRICT
) -> tuple[BundleProblem, SanitizationReport]:
    """STRICT rejects a camera that is not finite with 0 < f <= MAX_FOCAL_LENGTH.

    FILTER_INVALID_CAMERAS drops it, its observations and then every point with fewer than
    two views left, along with the remaining observation of such a point.
    """
    if SanitizeMode(mode) is SanitizeMode.STRICT:
        problem = parse_bal_text(text)
        require(problem.cameras[:, 6].max() <= MAX_FOCAL_LENGTH, "absurd focal length")
        return problem, SanitizationReport(SanitizeMode.STRICT)

    head = text.split(None, 3)
    require(len(head) >= 3, "the BAL header needs three counts")
    # Python itself accepts digit separators.
    cameras, points, count = (int(token.replace("_", "x")) for token in head[:3])
    require(min(cameras, points, count) > 0 and len(head) == 4, "BAL counts or data missing")
    raw = np.fromstring(head[3], dtype=np.float64, sep=" ")  # ValueError at a malformed number
    sizes = 4 * count, 9 * cameras, 3 * points
    require(raw.size == sum(sizes), "BAL counts do not match the data")
    parts = np.split(raw, np.cumsum(sizes[:2]))
    observed, views, landmarks = (part.reshape(-1, width) for part, width in zip(parts, (4, 9, 3)))
    pairs = observed[:, :2]
    whole = np.isfinite(pairs) & (pairs == np.floor(pairs))
    require(whole.all(), "an index is not an integer")
    require(((pairs >= 0) & (pairs < (cameras, points))).all(), "index out of range")
    pairs = pairs.astype(np.int64)

    focal = views[:, 6]
    valid = np.isfinite(views).all(axis=1) & (focal > 0.0) & (focal <= MAX_FOCAL_LENGTH)
    kept_cam = valid[pairs[:, 0]]
    seen = np.bincount(pairs[kept_cam, 1], minlength=points) >= 2
    kept = kept_cam & seen[pairs[:, 1]]
    problem = BundleProblem(
        views[valid],
        landmarks[seen],
        (np.cumsum(valid) - 1)[pairs[kept, 0]],
        (np.cumsum(seen) - 1)[pairs[kept, 1]],
        observed[kept, 2:],
    )
    dropped = (int(np.sum(~mask)) for mask in (valid, kept, seen))
    return problem, SanitizationReport(SanitizeMode.FILTER_INVALID_CAMERAS, *dropped)


def build_host_v2_library(directory: Path, config: BuildConfig = BuildConfig()) -> Path:
    library, sources = directory / "librootba_host_v2.so", [SOURCE_DIRECTORY / "rootba_host_v2.cpp"]
    _run(assemble_compile_command(config, BuildTarget.HOST_LIBRARY, sources, library))
    return library


def build_cuda_v4_library(
    directory: Path,
    config: BuildConfig = BuildConfig(),
    architectures: Sequence[str] = CUDA_ARCHITECTURES,
) -> Path:
    """Needs nvcc but no GPU."""
    search = os.environ.get("PATH", os.defpath) + ":/usr/local/cuda/bin"
    nvcc = shutil.which(config.nvcc, path=search)
    require(nvcc is not None, f"no CUDA compiler {config.nvcc}")
    library, sources = directory / "librootba_cuda_v4.so", [SOURCE_DIRECTORY / "rootba_cuda_v4.cu"]
    target = BuildTarget.CUDA_OBJECT
    command = assemble_compile_command(config, target, sources, library, architectures)
    _run([nvcc, *command[1:-1], "-shared"])  # instead of -c
    return library


_INT, _DOUBLE = ctypes.c_int32, ctypes.c_double
_INTS, _DOUBLES = ctypes.POINTER(_INT), ctypes.POINTER(_DOUBLE)
_COUNTERS = "lm_steps pcg_iterations operator_applications bad_obs jac_masked used_dense_schur"
# Fields follow the order in rootba_abi_v2.h.
ProblemStructF64 = _struct(
    "ProblemStructF64",
    (_INT, "camera_count point_count observation_count"),
    (_DOUBLES, "cameras points observations"),
    (_INTS, "camera_index point_index"),
)
ResultStructF64 = _struct(
    "ResultStructF64",
    (_INT, f"stop_reason {_COUNTERS}"),
    (_DOUBLE, "objective setup_ms solve_ms"),
    (ctypes.c_uint64, "peak_vram_bytes"),
    (_DOUBLES, "cameras points"),
)
_INPUTS = [ctypes.POINTER(ProblemStructF64), ctypes.POINTER(SettingsStruct)]
_SIGNATURES = {
    "rba_backend_kind": [],
    "rba_evaluate_f64": [*_INPUTS, _DOUBLES],
    "rba_solve_f64": [*_INPUTS, ctypes.POINTER(ResultStructF64)],
    "rba_compare_dense_implicit": [*_INPUTS, ctypes.POINTER(ctypes.c_float), _DOUBLES],
}


@dataclass(frozen=True)
class NativeSolutionV2:
    problem: BundleProblem
    objective: float  # by the FP64 oracle, as is the gradient
    gradient_inf_norm: float
    backend: BackendKind
    stop_reason: StopReason
    lm_steps: int
    pcg_iterations: int
    operator_applications: int
    bad_obs: int
    jac_masked: int
    used_dense_schur: bool
    setup_ms: float
    solve_ms: float
    peak_vram_bytes: int


def load_native_engine_v2(path: Path) -> NativeEngine:
    require(path.is_file(), f"no native library at {path}")
    library = ctypes.CDLL(str(path.resolve()))
    require(hasattr(library, "rba_abi_version"), "missing symbol rba_abi_version")
    probe = library.rba_abi_version
    probe.argtypes, probe.restype = [], ctypes.c_uint32
    version = probe()
    require(version == ABI_VERSION, f"ABI version {version} instead of {ABI_VERSION}")
    for name, arguments in _SIGNATURES.items():
        require(hasattr(library, name), f"missing ABI v2 symbol {name}")
        function = getattr(library, name)
        function.argtypes, function.restype = arguments, _INT
    return NativeEngine(library, tuple(BackendKind)[library.rba_backend_kind()])


def _move_origin(problem: BundleProblem, offset: Array) -> BundleProblem:
    """Keeps the residuals."""
    cameras = problem.cameras.copy()
    cameras[:, 3:6] -= _rotate(cameras, offset)
    return problem.with_state(cameras, problem.points + offset)


def _normalize_scene(problem: BundleProblem) -> tuple[BundleProblem, Array, float]:
    """In FP64, X -> scale * (X - centre) keeps the residuals."""
    centre = np.median(problem.points, axis=0)
    spread = float(np.median(np.linalg.norm(problem.points - centre, axis=1)))
    scale = 1.0 / (spread or 1.0)
    local = problem.cameras.copy()
    local[:, 3:6] = scale * (local[:, 3:6] + _rotate(local, centre))
    normalized = problem.with_state(local, scale * (problem.points - centre))
    return normalized, centre, scale


def _denormalize_state(
    problem: BundleProblem, cameras: Array, points: Array, centre: Array, scale: float
) -> BundleProblem:
    """Returns a normalized state to the original frame."""
    restored = cameras.copy()
    restored[:, 3:6] = restored[:, 3:6] / scale - _rotate(restored, centre)
    return problem.with_state(restored, points / scale + centre)


def _call(
    engine: NativeEngine, name: str, problem: BundleProblem, settings: SolverSettings, *out: object
) -> None:
    reals = problem.cameras, problem.points, problem.observations
    indices = [array.astype(np.int32) for array in (problem.camera_index, problem.point_index)]
    counts = problem.camera_count, problem.point_count, problem.observation_count
    pointers = [array.ctypes.data_as(_DOUBLES) for array in reals]
    pointers += [array.ctypes.data_as(_INTS) for array in indices]
    packed = ProblemStructF64(*counts, *pointers)
    status = NativeStatus(getattr(engine.library, name)(packed, pack_settings(settings), *out))
    require(status is NativeStatus.OK, f"{name} failed: {status.name}")


def evaluate_bundle_f64(
    problem: BundleProblem, settings: SolverSettings, engine: NativeEngine
) -> tuple[float, float]:
    """The objective and |J^T r|_inf as the engine computes them."""
    result = (_DOUBLE * 2)()
    # Far from the origin, Float2 lacks the digits for the gradient, which scaling would change.
    centred = _move_origin(problem, -problem.points.mean(axis=0))
    _call(engine, "rba_evaluate_f64", centred, settings, result)
    return result[0], result[1]


def solve_bundle_f64(
    problem: BundleProblem, settings: SolverSettings, engine: NativeEngine
) -> NativeSolutionV2:
    normalized, centre, scale = _normalize_scene(problem)
    state = np.empty_like(problem.cameras), np.empty_like(problem.points)
    pointers = [array.ctypes.data_as(_DOUBLES) for array in state]
    result = ResultStructF64(*[0] * 11, *pointers)
    _call(engine, "rba_solve_f64", normalized, settings, result)
    final = _denormalize_state(problem, *state, centre, scale)
    robust = settings.loss, settings.huber_delta
    *counters, dense = [getattr(result, name) for name in _COUNTERS.split()]
    return NativeSolutionV2(
        final,
        evaluate_objective(final, *robust).objective,
        evaluate_normal_gradient(final, *robust).inf_norm,
        engine.backend,
        tuple(StopReason)[result.stop_reason],
        *counters,
        bool(dense),
        result.setup_ms,
        result.solve_ms,
        result.peak_vram_bytes,
    )


def compare_dense_implicit_f64(
    problem: BundleProblem, settings: SolverSettings, engine: NativeEngine, x: Array
) -> float:
    """|S x - S(x)| / |S(x)| for the dense and matrix-free operators at initial damping."""
    require(np.shape(x) == (problem.cameras.size,), "x needs nine entries per camera")
    error = _DOUBLE()
    vector = float_pointer(np.ascontiguousarray(x, np.float32))
    centred = _move_origin(problem, -problem.points.mean(axis=0))
    _call(engine, "rba_compare_dense_implicit", centred, settings, vector, error)
    return error.value
