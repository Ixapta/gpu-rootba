"""Versioned solver result records and the objective parity contract.

A reported objective is never evidence: F(theta) is recomputed from the supplied final state
with the FP64 oracle, and a differing report is itself a finding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import NamedTuple

import numpy as np

from gpu_rootba.oracle import LossKind, evaluate_objective
from gpu_rootba.problem_io import (
    Array,
    BundleProblem,
    ProblemOrigin,
    problem_sha256,
    require,
)

RECORD_SCHEMA_VERSION = 1
PARITY_TOLERANCE = 1e-4


class SolverKind(StrEnum):  # auto() gives the lower-case member name
    CERES_CUDSS = auto()
    ROOTBA = auto()
    POWERBA = auto()
    MEGBA = auto()
    IXAPTA_FP32 = auto()


class Precision(StrEnum):
    FP32 = auto()
    FP64 = auto()
    MIXED = auto()


class Provenance(StrEnum):
    MEASURED_HARDWARE = auto()
    SYNTHETIC_SCHEMA_FIXTURE = auto()


class ParityVerdict(StrEnum):
    """PASS, or the reasons against it in order of precedence."""

    PASS = auto()
    PROBLEM_MISMATCH = auto()
    LOSS_MISMATCH = auto()
    SYNTHETIC_PROVENANCE = auto()
    NOT_A_BASELINE = auto()
    UNVERIFIABLE = auto()
    REPORTED_OBJECTIVE_MISMATCH = auto()
    REFERENCE_SUBOPTIMAL = auto()
    OUT_OF_TOLERANCE = auto()


class FinalState(NamedTuple):
    cameras: Array  # (C, 9) in the BAL convention
    points: Array  # (P, 3)


@dataclass(frozen=True, eq=False)
class SolverRecord:
    """One solver run. Enum names and nested lists, as decoded from JSON, are accepted.
    ``huber_delta`` has no effect with the L2 loss.
    """

    solver_kind: SolverKind
    solver_version: str
    precision: Precision
    hardware: str
    thread_count: int
    problem_sha256: str
    loss_kind: LossKind
    huber_delta: float
    final_state: FinalState | None
    reported_objective: float
    iteration_count: int
    wall_times_seconds: tuple[float, ...]
    provenance: Provenance
    schema_version: int = RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name, kind in (
            ("solver_kind", SolverKind),
            ("precision", Precision),
            ("loss_kind", LossKind),
            ("provenance", Provenance),
            ("wall_times_seconds", tuple),
        ):
            object.__setattr__(self, name, kind(getattr(self, name)))
        if self.final_state is not None:
            arrays = (np.array(values, dtype=np.float64) for values in self.final_state)
            object.__setattr__(self, "final_state", FinalState(*arrays))
        counts = self.schema_version, self.thread_count, self.iteration_count
        require(all(type(count) is int for count in counts), "counts must be integers")
        texts = self.solver_version, self.hardware, self.problem_sha256
        require(all(isinstance(text, str) and text for text in texts), "missing text field")
        times = self.wall_times_seconds
        for number in (self.huber_delta, self.reported_objective, *times):
            real = isinstance(number, int | float) and np.isfinite(float(number))
            require(real, "expected a finite real number")
        require(self.schema_version == RECORD_SCHEMA_VERSION, "unsupported record schema")
        require(self.thread_count > 0 and self.iteration_count >= 0, "invalid count")
        require(self.huber_delta > 0.0, "huber_delta must be positive")
        require(times and min(times) > 0.0, "raw wall times must be present and positive")
        require(re.fullmatch("[0-9a-f]{64}", self.problem_sha256), "malformed SHA-256")
        if self.solver_kind is SolverKind.CERES_CUDSS:
            version = re.match(r"(\d+)\.(\d+)", self.solver_version)
            recent = version and tuple(map(int, version.groups())) >= (2, 2)
            require(recent, "Ceres Solver 2.2 or later is needed")


@dataclass(frozen=True)
class ParityReport:
    verdict: ParityVerdict
    findings: tuple[ParityVerdict, ...]  # every reason against a pass
    candidate_objective: float | None
    reference_objective: float | None
    relative_gap: float | None  # signed (F_candidate - F_reference) / F_reference
    problem_origin: ProblemOrigin

    @property
    def passed(self) -> bool:
        return self.verdict is ParityVerdict.PASS


def classify_gap(relative_gap: float) -> ParityVerdict:
    """Classify a signed relative gap; the tolerance itself does not pass."""
    if abs(relative_gap) < PARITY_TOLERANCE:
        return ParityVerdict.PASS
    if relative_gap < 0.0:
        return ParityVerdict.REFERENCE_SUBOPTIMAL
    return ParityVerdict.OUT_OF_TOLERANCE


def recompute_objective(problem: BundleProblem, record: SolverRecord) -> float | None:
    """F(theta) of the record's final state and loss, or None if it cannot be verified."""
    final = record.final_state
    if (
        final is None
        or final.cameras.shape != problem.cameras.shape
        or final.points.shape != problem.points.shape
        or not (np.isfinite(final.cameras).all() and np.isfinite(final.points).all())
        or final.cameras[:, 6].min() <= 0.0
    ):
        return None
    state = problem.with_state(*final)
    objective = evaluate_objective(state, record.loss_kind, record.huber_delta).objective
    return objective if np.isfinite(objective) else None


def verify_sota_parity(
    problem: BundleProblem, candidate: SolverRecord, reference: SolverRecord
) -> ParityReport:
    """Compare two records on ``problem`` using only objectives recomputed from states."""
    records = (candidate, reference)
    digest = problem_sha256(problem)
    ours, theirs = (recompute_objective(problem, record) for record in records)
    verified = ours is not None and theirs is not None and theirs > 0.0
    same_problem = all(record.problem_sha256 == digest for record in records)
    same_loss = candidate.loss_kind is reference.loss_kind and (
        candidate.loss_kind is LossKind.L2 or candidate.huber_delta == reference.huber_delta
    )
    truthful = all(
        value is None or abs(record.reported_objective - value) < PARITY_TOLERANCE * value
        for record, value in zip(records, (ours, theirs), strict=True)
    )
    measured = all(record.provenance is Provenance.MEASURED_HARDWARE for record in records)
    v = ParityVerdict
    checks = {
        v.PROBLEM_MISMATCH: same_problem,
        v.LOSS_MISMATCH: same_loss,
        v.SYNTHETIC_PROVENANCE: measured,
        v.NOT_A_BASELINE: reference.solver_kind is not SolverKind.IXAPTA_FP32,
        v.UNVERIFIABLE: verified,
        v.REPORTED_OBJECTIVE_MISMATCH: truthful,
    }
    findings = [verdict for verdict, holds in checks.items() if not holds]
    gap = (ours - theirs) / theirs if verified and same_problem and same_loss else None
    if gap is not None and classify_gap(gap) is not v.PASS:
        findings.append(classify_gap(gap))
    verdict = findings[0] if findings else v.PASS
    return ParityReport(verdict, tuple(findings), ours, theirs, gap, problem.origin)
