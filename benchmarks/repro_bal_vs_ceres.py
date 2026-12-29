"""Solve local BAL files, or else one synthetic scene, and print the recorded baselines.

    PYTHONPATH=src python benchmarks/repro_bal_vs_ceres.py
    PYTHONPATH=src python benchmarks/repro_bal_vs_ceres.py --backend cuda problem.txt

The new runs go to standard output as canonical JSON, the recorded table to standard error.
Nothing is downloaded and Ceres is not run.
Exit codes: 0 success, 2 invalid usage, input or toolchain.
"""

import argparse
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path

import gpu_rootba.engine_v4 as engine_v4
import gpu_rootba.release_repro as release_repro
from gpu_rootba.bench_suite import ProblemKind, ProblemLog, canonical_json
from gpu_rootba.cli import _Parser, _report
from gpu_rootba.oracle import LossKind
from gpu_rootba.problem_io import BundleProblem
from gpu_rootba.scene_fixtures import SceneSpec, build_synthetic_scene


class Backend(StrEnum):
    HOST = "host"
    CUDA = "cuda"


BUILDERS = {
    Backend.HOST: engine_v4.build_host_v2_library,
    Backend.CUDA: engine_v4.build_cuda_v4_library,
}


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path, nargs="*", help="BAL text files")
    parser.add_argument("--backend", type=Backend, choices=Backend, default=Backend.HOST)
    parser.add_argument("--library", type=Path, help="a built ABI v2 library, for any backend")
    modes = engine_v4.SanitizeMode
    parser.add_argument("--sanitize-mode", type=modes, choices=modes, default=modes.STRICT)
    return parser


def _load(args: argparse.Namespace) -> list[tuple[str, BundleProblem]]:
    if not args.scenes:
        return [("synthetic-smoke", build_synthetic_scene(SceneSpec()))]
    texts = [(path.name, path.read_text()) for path in args.scenes]
    return [
        (name, engine_v4.sanitize_bal_text(text, args.sanitize_mode)[0]) for name, text in texts
    ]


def main(argv: Sequence[str] | None = None) -> int:
    log = ProblemLog()
    with log.collecting(ProblemKind.USAGE, "benchmark"), tempfile.TemporaryDirectory() as new:
        args = _parser().parse_args(argv)
        scenes = _load(args)
        library = args.library
        if library is None:
            library = BUILDERS[args.backend](Path(new))
        engine = engine_v4.load_native_engine_v2(library)
        records = [
            release_repro.run_repro_benchmark(problem, loss, engine, name)
            for name, problem in scenes
            for loss in LossKind
        ]
        document = {"backend": engine.backend.name, "records": [asdict(item) for item in records]}
        print(canonical_json(document))
        print(f"## Recorded, not run here: {release_repro.BASELINE_PLATFORM}\n", file=sys.stderr)
        print(release_repro.render_markdown_summary(), file=sys.stderr)
    return _report(log, 2) if log else 0


if __name__ == "__main__":
    sys.exit(main())
