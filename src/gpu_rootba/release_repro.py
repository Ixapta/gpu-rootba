"""Recorded RTX 3090 baselines, and the checks that a release has to pass against them.

The baselines record one measurement campaign: nothing here re-measures them.
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from gpu_rootba.engine_v4 import evaluate_bundle_f64, solve_bundle_f64
from gpu_rootba.native_runtime import BackendKind, NativeEngine, SolverSettings
from gpu_rootba.oracle import LossKind, evaluate_objective
from gpu_rootba.problem_io import BundleProblem, problem_sha256, require
from gpu_rootba.sota_contract import PARITY_TOLERANCE

BASELINE_PLATFORM = "RTX 3090 (sm_86), driver 580.82.09, nvcc 13.0.88, Ceres 2.2.0"
CERES_CAVEAT = (
    "The Ceres runs were bounded in time and iterations, and several ended in NO_CONVERGENCE or "
    "at their iteration limit (30-51 iterations). The record does not say which; runs marked † "
    "stopped more than 1e-4 above the engine. Ceres times are times to stop, not to convergence."
)


class CeresSolver(StrEnum):
    ITERATIVE_SCHUR = "IS"
    CUDA = "CUDA"


class CeresTerminationNote(StrEnum):
    """What the recorded objectives show about how a bounded Ceres run ended."""

    REACHED_ENGINE_OBJECTIVE = "within 1e-4"
    NO_CONVERGENCE_OR_CAP_POSSIBLE = "higher †"
    OBJECTIVE_NOT_RECORDED = "not recorded"


@dataclass(frozen=True)
class CeresRun:
    solver: CeresSolver
    total_ms: float
    objective: float | None  # None if the campaign recorded only the time


@dataclass(frozen=True)
class LossBaseline:
    total_ms: float
    solve_ms: float
    objective: float  # by the host FP64 oracle
    ceres: tuple[CeresRun, ...]

    def signed_gap(self, run: CeresRun) -> float | None:
        """Relative to Ceres; negative where the engine reached the lower objective."""
        if run.objective is None:
            return None
        return (self.objective - run.objective) / run.objective

    def termination_note(self, run: CeresRun) -> CeresTerminationNote:
        gap = self.signed_gap(run)
        if gap is None:
            return CeresTerminationNote.OBJECTIVE_NOT_RECORDED
        if gap < -PARITY_TOLERANCE:
            return CeresTerminationNote.NO_CONVERGENCE_OR_CAP_POSSIBLE
        return CeresTerminationNote.REACHED_ENGINE_OBJECTIVE


@dataclass(frozen=True)
class ReferenceSceneBaseline:
    scene: str
    camera_count: int
    point_count: int
    observation_count: int
    huber: LossBaseline
    l2: LossBaseline
    peak_vram_mb: float  # on the GPU; the record has no host RSS

    @property
    def counts(self) -> tuple[int, int, int]:
        return self.camera_count, self.point_count, self.observation_count


_IS, _CUDA = CeresSolver
REFERENCE_BASELINES: tuple[ReferenceSceneBaseline, ...] = (
    ReferenceSceneBaseline(
        *("Ladybug-49", 49, 7776, 31843),
        LossBaseline(
            *(81.8, 73.3, 7648.54),
            (CeresRun(_IS, 1836.3, 7648.58), CeresRun(_CUDA, 2837.9, None)),
        ),
        LossBaseline(39.0, 33.8, 13345.43, (CeresRun(_CUDA, 1249.9, 13344.26),)),
        peak_vram_mb=11.4,
    ),
    ReferenceSceneBaseline(
        *("Ladybug-138", 138, 19878, 85217),
        LossBaseline(159.2, 143.4, 33170.61, (CeresRun(_CUDA, 4321.6, 33276.18),)),
        LossBaseline(73.9, 63.1, 59375.31, (CeresRun(_CUDA, 5103.0, 59526.20),)),
        peak_vram_mb=35.1,
    ),
    ReferenceSceneBaseline(
        *("Trafalgar-257", 257, 65132, 225911),
        LossBaseline(1309.6, 1287.8, 66211.59, (CeresRun(_CUDA, 5049.4, 66898.62),)),
        LossBaseline(999.7, 974.7, 96474.18, (CeresRun(_CUDA, 17368.3, 96656.05),)),
        peak_vram_mb=96.9,
    ),
    ReferenceSceneBaseline(
        *("Dubrovnik-356", 356, 226730, 1255268),
        LossBaseline(1159.6, 959.2, 347426.9, (CeresRun(_CUDA, 130860.3, 347746.8),)),
        LossBaseline(1580.5, 1377.4, 492224.7, (CeresRun(_CUDA, 56917.7, 493929.8),)),
        peak_vram_mb=482.9,
    ),
    ReferenceSceneBaseline(
        *("Ladybug-1723", 1723, 156502, 678718),
        LossBaseline(1029.5, 984.6, 258380.6, (CeresRun(_IS, 107904.1, 258973.9),)),
        LossBaseline(330.5, 287.8, 381395.4, (CeresRun(_IS, 48814.9, 381705.9),)),
        peak_vram_mb=130.1,
    ),
    # Without the 4 corrupted cameras of the raw file, whose |f| exceeds 2e11.
    ReferenceSceneBaseline(
        *("Venice-1778-sanitized", 1774, 991839, 4990556),
        LossBaseline(4829.6, 4484.4, 1156710.0, (CeresRun(_IS, 227494.1, 1216650.0),)),
        LossBaseline(11726.5, 11414.6, 1568687.0, (CeresRun(_IS, 221145.0, 9577844.0),)),
        peak_vram_mb=934.6,
    ),
)


@dataclass(frozen=True)
class PtxasSummary:
    """Sizes are sums over the kernels and any device functions that were not inlined."""

    kernels: tuple[str, ...]
    stack_bytes: int
    spill_store_bytes: int
    spill_load_bytes: int

    @property
    def clean(self) -> bool:
        return self.stack_bytes == self.spill_store_bytes == self.spill_load_bytes == 0


_LOG_ENTRY = re.compile(r"Compiling entry function '([^']+)'")
_LOG_USAGE = re.compile(
    r"Function properties for (\S+)\s+(\d+) bytes stack frame, "
    r"(\d+) bytes spill stores, (\d+) bytes spill loads"
)


def parse_ptxas_log(log_text: str) -> PtxasSummary:
    """Reads the output of ``nvcc --ptxas-options=-v``.

    ValueError unless the log gives numbers for every kernel that it says was compiled.
    """
    entries = Counter(_LOG_ENTRY.findall(log_text))
    rows = _LOG_USAGE.findall(log_text)
    require(entries, "the ptxas log names no kernel")
    names, *sizes = zip(*rows) if rows else ((),)
    missing = entries - Counter(names)
    require(not missing, f"no stack and spill numbers for {', '.join(missing)}")
    complete = len(rows) == log_text.count("Function properties for ")
    require(complete, "the ptxas log has unreadable function properties")
    # ptxas prints this for recursion and similar, where its number is only a guess.
    require("statically determined" not in log_text, "a kernel has a stack of unknown size")
    return PtxasSummary(names, *(sum(map(int, column)) for column in sizes))


@dataclass(frozen=True)
class PtxCheckResult:
    kernels: tuple[str, ...]
    f64_instructions: tuple[str, ...]  # every opcode or declaration of type .f64, in order

    @property
    def clean(self) -> bool:
        """Text without a kernel proves nothing and is not clean."""
        return len(self.kernels) > 0 and not self.f64_instructions


def check_ptx_f64_clean(ptx_text: str) -> PtxCheckResult:
    """The type is ``.f64``; ``%f64`` is just the 64th FP32 register."""
    code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", ptx_text, flags=re.DOTALL)
    kernels = re.findall(r"\.entry\s+([\w$]+)", code)
    return PtxCheckResult(tuple(kernels), tuple(re.findall(r"[\w.]*\.f64\b[\w.]*", code)))


class VerdictKind(StrEnum):
    PASS = "pass"
    FAIL = "fail"


class FailureReason(StrEnum):
    NO_PTX_KERNEL = "the PTX defines no kernel"
    F64_PTX = "the PTX uses .f64"
    STACK_FRAME = "a kernel has a stack frame"
    SPILL_STORES = "a kernel spills registers"
    SPILL_LOADS = "a kernel reloads spilled registers"
    OBJECTIVE_GAP = "the objective is not within the tolerance of the reference"


@dataclass(frozen=True)
class RegressionReport:
    verdict: VerdictKind
    failures: tuple[FailureReason, ...]
    ptx: PtxCheckResult
    ptxas: PtxasSummary
    relative_gap: float


def relative_gap(solved: float, reference: float) -> float:
    """|solved - reference| / reference; infinite without a positive reference."""
    return abs(solved - reference) / reference if reference > 0.0 else float("inf")


def verify_regression_contract(
    ptx_text: str,
    ptxas_log: str,
    solved_objective: float,
    reference_objective: float,
    relative_tolerance: float = PARITY_TOLERANCE,
) -> RegressionReport:
    """Collects every violation. An unreadable log raises ValueError, as it is no evidence."""
    require(0.0 < relative_tolerance < 1.0, "the tolerance must lie between 0 and 1")
    ptx, ptxas = check_ptx_f64_clean(ptx_text), parse_ptxas_log(ptxas_log)
    gap = relative_gap(solved_objective, reference_objective)
    held = {
        FailureReason.NO_PTX_KERNEL: len(ptx.kernels) > 0,
        FailureReason.F64_PTX: not ptx.f64_instructions,
        FailureReason.STACK_FRAME: ptxas.stack_bytes == 0,
        FailureReason.SPILL_STORES: ptxas.spill_store_bytes == 0,
        FailureReason.SPILL_LOADS: ptxas.spill_load_bytes == 0,
        FailureReason.OBJECTIVE_GAP: gap < relative_tolerance,  # false for NaN
    }
    failures = tuple(reason for reason, holds in held.items() if not holds)
    verdict = VerdictKind.FAIL if failures else VerdictKind.PASS
    return RegressionReport(verdict, failures, ptx, ptxas, gap)


@dataclass(frozen=True)
class ReproRecord:
    scene: str
    problem_sha256: str
    camera_count: int
    point_count: int
    observation_count: int
    loss: LossKind
    backend: str  # HOST is the CPU fallback, whose times say nothing about a GPU
    setup_ms: float
    solve_ms: float
    peak_vram_bytes: int | None  # None on the host
    initial_objective: float
    objective: float  # by the host FP64 oracle, as is the initial one
    engine_oracle_gap: float  # engine against oracle at the final state
    gradient_inf_norm: float
    lm_steps: int
    stop_reason: str
    recorded_gap: float | None  # signed, to the recorded engine F of a scene of this size


def run_repro_benchmark(
    problem: BundleProblem, loss: LossKind, engine: NativeEngine, scene_label: str
) -> ReproRecord:
    """Solves once with the default settings and judges the final state in FP64."""
    settings = SolverSettings(LossKind(loss))
    solution = solve_bundle_f64(problem, settings, engine)
    by_engine, _ = evaluate_bundle_f64(solution.problem, settings, engine)
    counts = problem.camera_count, problem.point_count, problem.observation_count
    recorded = [
        getattr(baseline, settings.loss.value).objective
        for baseline in REFERENCE_BASELINES
        if baseline.counts == counts
    ]
    return ReproRecord(
        scene_label,
        problem_sha256(problem),
        *counts,
        settings.loss,
        solution.backend.name,
        solution.setup_ms,
        solution.solve_ms,
        solution.peak_vram_bytes if solution.backend is BackendKind.CUDA else None,
        evaluate_objective(problem, settings.loss, settings.huber_delta).objective,
        solution.objective,
        relative_gap(by_engine, solution.objective),
        solution.gradient_inf_norm,
        solution.lm_steps,
        solution.stop_reason.name,
        (solution.objective - recorded[0]) / recorded[0] if recorded else None,
    )


def _objective(value: float | None) -> str:
    """With the decimals of the record, which depend on the magnitude."""
    if value is None:
        return "n/a"
    return f"{value:.{2 if value < 1e5 else 1 if value < 1e6 else 0}f}"


def render_markdown_summary(
    baselines: Sequence[ReferenceSceneBaseline] = REFERENCE_BASELINES,
) -> str:
    """The table in the README, with one row per Ceres run."""
    header = "Scene", "Cameras/points/observations", "Loss", "Engine total / solve (ms)"
    header += "Engine F", "Ceres run", "Ceres (ms)", "Ceres F", "Gap to Ceres"
    header += "Ceres note", "GPU peak VRAM (MB)"
    rows = [
        (
            baseline.scene,
            "/".join(map(str, baseline.counts)),
            label,
            f"{ours.total_ms:.1f} / {ours.solve_ms:.1f}",
            _objective(ours.objective),
            run.solver.value,
            f"{run.total_ms:.1f}",
            _objective(run.objective),
            "n/a" if run.objective is None else f"{ours.signed_gap(run):+.1e}",
            ours.termination_note(run).value,
            f"{baseline.peak_vram_mb:.1f}",
        )
        for baseline in baselines
        for label, ours in (("Huber", baseline.huber), ("L2", baseline.l2))
        for run in ours.ceres
    ]
    lines = [f"| {' | '.join(line)} |" for line in (header, ["-"] * len(header), *rows)]
    return "\n".join([*lines, "", CERES_CAVEAT])
