"""Manifests of locally stored benchmark scenes, their coverage, and FP64 state judgements.

Nothing is downloaded. Suite and family come from the manifest, never from a file name.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from enum import StrEnum, auto
from pathlib import Path, PureWindowsPath
from typing import NamedTuple

import numpy as np

import gpu_rootba.problem_io as io
import gpu_rootba.sota_contract as sota
from gpu_rootba.oracle import (
    LossKind,
    evaluate_normal_gradient,
    evaluate_objective,
    solve_reference_fp64,
)

BAL_SCENE_COUNT = 97
GRADIENT_TARGET = 1e-3  # final / initial |J^T r|_inf
COLMAP_FILES = ("cameras.txt", "images.txt", "points3D.txt")
_DENSE_ENTRIES = 20_000_000  # largest Jacobian given to the dense FP64 reference
_OBJECTIVE_LIMIT = 1e30  # keeps FP32 sums finite
_KNOWN = OSError, ValueError, TypeError, LookupError, AttributeError, RuntimeError, ArithmeticError


class ProblemKind(StrEnum):
    USAGE = auto()
    UNREADABLE = auto()
    MALFORMED = auto()
    UNKNOWN_FIELD = auto()
    UNKNOWN_VALUE = auto()
    UNSAFE_PATH = auto()
    DIGEST_MISMATCH = auto()
    DUPLICATE_DIGEST = auto()


class InputProblem(NamedTuple):
    kind: ProblemKind
    detail: str


class _Collector(NamedTuple):
    log: ProblemLog
    kind: ProblemKind
    subject: str

    def __enter__(self) -> None:
        pass

    def __exit__(self, kind: object, error: object, trace: object) -> bool:
        expected = isinstance(error, _KNOWN)
        if expected:
            reason = getattr(error, "strerror", None) or str(error)
            self.log.expect(None, self.kind, f"{self.subject}: {' '.join(reason.split())}")
        return expected


class ProblemLog(list[InputProblem]):
    def expect(self, condition: object, kind: ProblemKind, detail: str) -> bool:
        if not condition:
            self.append(InputProblem(kind, detail))
        return bool(condition)

    def collecting(self, kind: ProblemKind, subject: str) -> _Collector:
        """Record what a strict decoder raises on untrusted data."""
        return _Collector(self, kind, subject)


class Suite(StrEnum):
    BAL = auto()
    ONE_DSFM = auto()
    COLMAP = auto()


class Family(StrEnum):
    LADYBUG = auto()
    TRAFALGAR = auto()
    DUBROVNIK = auto()
    VENICE = auto()
    FINAL = auto()
    INTERNET_COLLECTION = auto()  # 1DSfM
    RECONSTRUCTION = auto()  # COLMAP


class SceneFormat(StrEnum):
    BAL_TEXT = auto()
    COLMAP_TEXT = auto()  # a directory with COLMAP_FILES


BAL_FAMILIES = tuple(Family)[:5]
_FAMILIES = {
    Suite.BAL: BAL_FAMILIES,
    Suite.ONE_DSFM: (Family.INTERNET_COLLECTION,),
    Suite.COLMAP: (Family.RECONSTRUCTION,),
}


@dataclass(frozen=True)
class ManifestScene:
    suite: Suite
    family: Family
    path: Path  # resolved
    sha256: str
    format: SceneFormat
    loss: LossKind
    huber_delta: float


class BenchmarkManifest(NamedTuple):
    scenes: tuple[ManifestScene, ...]  # empty if any problem
    problems: tuple[InputProblem, ...]


class CoverageSummary(NamedTuple):
    bal_scene_count: int
    missing_bal_families: tuple[Family, ...]
    reconstruction_count: int  # 1DSfM and COLMAP
    digests: tuple[str, ...]

    @property
    def bal_complete(self) -> bool:
        return self.bal_scene_count == BAL_SCENE_COUNT and not self.missing_bal_families

    @property
    def complete(self) -> bool:
        return self.bal_complete and self.reconstruction_count > 0


@dataclass(frozen=True, eq=False)
class SceneCase:
    problem: io.BundleProblem
    loss: LossKind
    huber_delta: float
    file_sha256: str | None = None  # None for generated scenes


class StateJudgement(NamedTuple):
    objective: float
    relative_gap: float | None  # signed; None without an FP64 reference
    gradient: float
    initial_gradient: float

    @property
    def at_parity(self) -> bool:
        gap = self.relative_gap
        return gap is not None and sota.classify_gap(gap) is sota.ParityVerdict.PASS

    @property
    def stationary(self) -> bool:
        return self.gradient <= GRADIENT_TARGET * self.initial_gradient


def canonical_json(value: object) -> str:
    """Sorted keys, no spaces, round-trip floats; NaN and infinity are rejected."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path: Path, subject: str, log: ProblemLog) -> object:
    with log.collecting(ProblemKind.UNREADABLE, subject):
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _scene_files(path: Path, layout: SceneFormat) -> list[Path]:
    if layout is SceneFormat.BAL_TEXT:
        return [path]
    return [path / name for name in COLMAP_FILES]


def scene_sha256(path: Path, layout: SceneFormat) -> str:
    """SHA-256 of a BAL file, or of the joined hexadecimal file digests for COLMAP."""
    parts = [hashlib.sha256(p.read_bytes()).hexdigest() for p in _scene_files(path, layout)]
    return hashlib.sha256("".join(parts).encode()).hexdigest() if parts[1:] else parts[0]


def read_scene(path: Path, layout: SceneFormat, log: ProblemLog) -> io.BundleProblem | None:
    """The scene, or None if a problem was added to ``log``."""
    parse = io.parse_bal_text if layout is SceneFormat.BAL_TEXT else io.parse_colmap_text
    with log.collecting(ProblemKind.UNREADABLE, f"scene {path}"):
        problem = parse(*(p.read_text(encoding="utf-8") for p in _scene_files(path, layout)))
        defined = evaluate_objective(problem).objective < _OBJECTIVE_LIMIT
        io.require(defined, "the initial projection is undefined or overflows")
        return problem
    return None


def _manifest_scene(
    root: Path, entry: object, subject: str, log: ProblemLog
) -> ManifestScene | None:
    count = len(log)
    names = {item.name for item in fields(ManifestScene)}
    differing = sorted(set(entry) ^ names) if isinstance(entry, dict) else ["not an object"]
    detail = f"{subject}: unknown or missing fields: {', '.join(differing)}"
    if not log.expect(not differing, ProblemKind.UNKNOWN_FIELD, detail):
        return None
    text, digest, delta = entry["path"], entry["sha256"], entry["huber_delta"]
    with log.collecting(ProblemKind.UNKNOWN_VALUE, subject):
        suite, family = Suite(entry["suite"]), Family(entry["family"])
        io.require(family in _FAMILIES[suite], f"family {family} does not belong to suite {suite}")
        layout, loss = SceneFormat(entry["format"]), LossKind(entry["loss"])
        valid = type(delta) in (int, float) and 0.0 < delta < _OBJECTIVE_LIMIT
        io.require(valid, "huber_delta must be positive")
        io.require(isinstance(text, str) and "\0" not in text, "path must be a string")
    if len(log) > count:
        return None
    path = (root / text).resolve()
    absolute = Path(text).is_absolute() or PureWindowsPath(text).is_absolute()
    # Resolved, so that a symbolic link cannot leave the directory either.
    inside = all(part.resolve().is_relative_to(root) for part in _scene_files(path, layout))
    detail = f"{subject}: the path must stay in the manifest directory"
    if log.expect(inside and not absolute, ProblemKind.UNSAFE_PATH, detail):
        with log.collecting(ProblemKind.UNREADABLE, subject):
            same = scene_sha256(path, layout) == digest
            if log.expect(same, ProblemKind.DIGEST_MISMATCH, f"{subject}: digest mismatch"):
                return ManifestScene(suite, family, path, digest, layout, loss, float(delta))
    return None


def load_benchmark_manifest(path: Path) -> BenchmarkManifest:
    """Read ``{"schema_version": 1, "scenes": [...]}``; any problem rejects the whole manifest."""
    log = ProblemLog()
    document = read_json(path, "manifest", log)
    shaped = isinstance(document, dict) and set(document) == {"schema_version", "scenes"}
    detail = "manifest: expected the fields schema_version and scenes"
    if not log and log.expect(shaped, ProblemKind.UNKNOWN_FIELD, detail):
        valid = document["schema_version"] == 1 and isinstance(document["scenes"], list)
        log.expect(valid, ProblemKind.MALFORMED, "manifest: expected version 1 and a scene list")
    entries = [] if log else document["scenes"]
    root, seen, scenes = path.parent.resolve(), set(), []
    for position, entry in enumerate(entries):
        subject = f"manifest scene {position}"
        scene = _manifest_scene(root, entry, subject, log)
        if scene is not None:
            fresh = scene.sha256 not in seen
            log.expect(fresh, ProblemKind.DUPLICATE_DIGEST, f"{subject}: duplicate digest")
            seen.add(scene.sha256)
            scenes.append(scene)
    return BenchmarkManifest(() if log else tuple(scenes), tuple(log))


def summarize_coverage(scenes: Iterable[ManifestScene]) -> CoverageSummary:
    scenes = tuple(scenes)
    families = [scene.family for scene in scenes if scene.suite is Suite.BAL]
    missing = tuple(family for family in BAL_FAMILIES if family not in families)
    digests = tuple(sorted(scene.sha256 for scene in scenes))
    return CoverageSummary(len(families), missing, len(scenes) - len(families), digests)


def reference_objective(case: SceneCase, records: Sequence[sota.SolverRecord] = ()) -> float | None:
    """Converged FP64 objective, or None. A scene too large for the dense oracle uses the best
    measured FP64 state of an external solver, whose objective is recomputed here."""
    problem = case.problem
    unknowns = problem.cameras.size + problem.points.size
    if 2 * problem.observation_count * unknowns <= _DENSE_ENTRIES:
        solution = solve_reference_fp64(problem, case.loss, case.huber_delta)
        return solution.objective if solution.converged else None
    digest = io.problem_sha256(problem)
    objectives = (
        sota.recompute_objective(problem, record)
        for record in records
        if record.problem_sha256 == digest
        and record.precision is sota.Precision.FP64
        and record.solver_kind is not sota.SolverKind.IXAPTA_FP32
        and record.provenance is sota.Provenance.MEASURED_HARDWARE
        and same_loss(case, record)
    )
    return min((value for value in objectives if value is not None), default=None)


def same_loss(case: SceneCase, record: sota.SolverRecord) -> bool:
    equal_delta = case.loss is LossKind.L2 or record.huber_delta == case.huber_delta
    return record.loss_kind is case.loss and equal_delta


def judge_state(
    case: SceneCase, state: io.BundleProblem, reference: float | None
) -> StateJudgement:
    robust = case.loss, case.huber_delta
    objective = evaluate_objective(state, *robust).objective
    gap = None
    if reference is not None:
        gap = (objective - reference) / reference if reference > 0.0 else float(objective > 0.0)
    initial = evaluate_normal_gradient(case.problem, *robust).inf_norm
    final = evaluate_normal_gradient(state, *robust).inf_norm
    io.require(np.isfinite([objective, initial, final]).all(), "the state overflows FP64")
    return StateJudgement(objective, gap, final, initial)
