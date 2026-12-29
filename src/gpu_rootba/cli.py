"""Command line: ``python -m gpu_rootba.cli solve``.

Exit codes: 0 success, 1 failed solve, 2 invalid usage or input.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

from gpu_rootba.bench_suite import (
    ProblemKind,
    ProblemLog,
    SceneCase,
    SceneFormat,
    canonical_json,
    judge_state,
    read_scene,
)
from gpu_rootba.native_build import build_native_library
from gpu_rootba.native_runtime import (
    NativeEngine,
    SolverSettings,
    load_native_engine,
    solve_bundle_native,
)
from gpu_rootba.oracle import LossKind
from gpu_rootba.problem_io import problem_sha256, require, write_bal_text
from gpu_rootba.reference_fp32 import PreconditionerKind

# The package imports this module, which ``python -m`` then runs; that is harmless.
warnings.filterwarnings("ignore", message=f".*{__name__}.* found in sys.modules", module="runpy")

DEFAULT_SETTINGS = SolverSettings(LossKind.HUBER, PreconditionerKind.POWER_SERIES)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)  # instead of printing the usage


def _huber_delta(text: str) -> float:
    value = float(text)
    require(1e-3 <= value <= 1e6, "out of range")  # argparse writes the message
    return value


def _open_engine(library: Path | None, log: ProblemLog) -> NativeEngine | None:
    if log:
        return None
    subject = f"native library {library or '(building it needs a C++ compiler)'}"
    with log.collecting(ProblemKind.UNREADABLE, subject), tempfile.TemporaryDirectory() as built:
        path = library or build_native_library(Path(built))
        return load_native_engine(path)  # stays mapped after the file is gone
    return None


def _write(path: Path, text: str, log: ProblemLog) -> None:
    with log.collecting(ProblemKind.USAGE, f"cannot write {path}"):
        path.write_text(text, encoding="utf-8")


def _solve(arguments: argparse.Namespace, log: ProblemLog) -> int:
    layout = SceneFormat.BAL_TEXT if arguments.bal else SceneFormat.COLMAP_TEXT
    problem = read_scene(arguments.bal or arguments.colmap, layout, log)
    engine = _open_engine(arguments.library, log)
    if log:
        return 2
    case = SceneCase(problem, arguments.loss, arguments.huber_delta)
    settings = replace(DEFAULT_SETTINGS, loss=case.loss, huber_delta=case.huber_delta)
    failures = ProblemLog()
    with failures.collecting(ProblemKind.MALFORMED, "solve"):
        solution = solve_bundle_native(problem, settings, engine)
        judged = judge_state(case, solution.problem, None)
    if failures:
        return _report(failures, 1)
    summary = {
        "problem_sha256": problem_sha256(problem),
        "state_sha256": problem_sha256(solution.problem),
        "converged": judged.stationary,
        "objective_fp64": judged.objective,
        "gradient_inf_norm_fp64": judged.gradient,
        "settings": asdict(settings),
    }
    names = ("backend", "stop_reason", "lm_steps", "pcg_iterations", "operator_applications")
    summary |= {name: getattr(solution, name) for name in names}
    _write(arguments.output_state, write_bal_text(solution.problem), log)
    _write(arguments.output_summary, canonical_json(summary) + "\n", log)
    print(f"solve: converged {judged.stationary}, FP64 objective {judged.objective!r}")
    return 0 if judged.stationary else 1


def _parser() -> _Parser:
    parser = _Parser(prog="python -m gpu_rootba.cli", description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    solve = commands.add_parser("solve", help="refine one scene")
    source = solve.add_mutually_exclusive_group(required=True)
    source.add_argument("--bal", type=Path, help="BAL text file")
    source.add_argument("--colmap", type=Path, help="directory of a text model")
    solve.add_argument("--output-state", type=Path, required=True)
    solve.add_argument("--output-summary", type=Path, required=True)
    solve.add_argument("--loss", type=LossKind, default=LossKind.HUBER, help="l2 or huber")
    solve.add_argument("--huber-delta", type=_huber_delta, default=1.0)
    solve.add_argument("--library", type=Path, help="native library; built if absent")
    solve.set_defaults(run=_solve, outputs=("output_state", "output_summary"))
    return parser


def _report(problems: ProblemLog, code: int) -> int:
    more = f" (and {len(problems) - 1} more)" if len(problems) > 1 else ""
    print(f"error: {problems[0].kind}: {problems[0].detail}{more}", file=sys.stderr)
    return code


def _check_outputs(arguments: argparse.Namespace, log: ProblemLog) -> None:
    """Before any work is done; no output may replace an input."""
    paths = [item.resolve() for item in vars(arguments).values() if isinstance(item, Path)]
    for path in (getattr(arguments, name).resolve() for name in arguments.outputs):
        usable = path.parent.is_dir() and not path.is_dir()
        free = paths.count(path) == 1 and path.parent not in paths  # a COLMAP model
        detail = f"{path} cannot be written or is an input"
        log.expect(usable and free, ProblemKind.USAGE, detail)


def main(argv: Sequence[str] | None = None) -> int:
    log, arguments = ProblemLog(), None
    with log.collecting(ProblemKind.USAGE, "arguments"):
        arguments = _parser().parse_args(argv)
        _check_outputs(arguments, log)
    code = 2 if log else arguments.run(arguments, log)
    return _report(log, 2) if log else code


if __name__ == "__main__":
    sys.exit(main())
