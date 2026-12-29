"""Command line for BAL, COLMAP and Nerfstudio: ``python -m gpu_rootba.pkg_cli``.

Exit codes: 0 success, 1 solver failure, 2 invalid usage or input. The JSON is deterministic;
timings go to standard error. Without ``--library`` the ABI v2 library for ``--backend`` is built
first; a given library determines the backend itself.
"""

import ctypes
import shutil
import sys
import tempfile
import warnings
from argparse import Namespace
from collections.abc import Callable, Sequence
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path

import gpu_rootba.adapters as adapters
import gpu_rootba.engine_v4 as engine_v4
import gpu_rootba.native_build as native_build
import gpu_rootba.oracle as oracle
from gpu_rootba.bench_suite import (
    GRADIENT_TARGET,
    ProblemKind,
    ProblemLog,
    canonical_json,
)
from gpu_rootba.cli import _huber_delta, _Parser, _report
from gpu_rootba.native_runtime import (
    BackendKind,
    NativeEngine,
    SolverSettings,
    load_native_engine,
)
from gpu_rootba.problem_io import BundleProblem, problem_sha256, require, write_bal_text
from gpu_rootba.scene_fixtures import SceneSpec, build_synthetic_scene

warnings.filterwarnings("ignore", message=".*pkg_cli", module="runpy")  # as in ``cli``

PACKAGE_VERSION = "0.1.0"  # the package itself is still being imported here
_COUNTS = "origin", "camera_count", "point_count", "observation_count"
_WORK = "stop_reason", "lm_steps", "pcg_iterations", "operator_applications", "bad_obs"
_REQUIRED = "--output-dir", "--output-transforms"
Loaded = tuple[BundleProblem, dict, Callable[[BundleProblem], None]]


def _positive_int(text: str) -> int:
    value = int(text)
    require(0 < value < 2**31, "out of range")  # argparse writes the message
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    require(1e-30 <= value <= 1e30, "out of range")  # positive and finite in FP32 too
    return value


def _pcg_tolerance(text: str) -> float:
    value = _positive_float(text)
    require(value <= 1.0 - 2.0**-24, "out of range")  # the last FP32 number below 1
    return value


_TUNING = {  # by SolverSettings field
    "max_lm_steps": _positive_int,
    "pcg_tolerance": _pcg_tolerance,
    "initial_damping": _positive_float,
}


def _load_bal(args: Namespace) -> Loaded:
    if args.input is None:
        problem, details = build_synthetic_scene(SceneSpec(seed=args.seed)), {}
    else:
        text = args.input.read_text()
        problem, report = engine_v4.sanitize_bal_text(text, args.sanitize_mode)
        details = {"sanitization": asdict(report)}

    def save(refined: BundleProblem) -> None:
        if args.output_state is not None:
            args.output_state.write_text(write_bal_text(refined))

    return problem, details, save


def _load_colmap(args: Namespace) -> Loaded:
    model = adapters.read_colmap_model(args.input, args.input_format)
    binary = args.output_format is adapters.ColmapFormat.BINARY

    def save(refined: BundleProblem) -> None:
        args.output_dir.mkdir(exist_ok=True)
        write = adapters.write_colmap_binary if binary else adapters.write_colmap_text
        write(adapters.bundle_to_colmap(model, refined), args.output_dir)

    return adapters.colmap_to_bundle(model), {}, save


def _load_nerfstudio(args: Namespace) -> Loaded:
    model, tracks = args.colmap_model, args.tracks_json
    message = "transforms.json has no 3D tracks: give one of --colmap-model and --tracks-json"
    require((model is None) != (tracks is None), message)
    transforms = adapters.read_nerfstudio_transforms(args.input)
    if model is None:
        tracks = adapters.read_tracks_json(tracks)
    else:
        tracks = adapters.tracks_from_colmap(transforms, adapters.read_colmap_model(model))

    def save(refined: BundleProblem) -> None:
        updated = adapters.update_nerfstudio_transforms(transforms, refined)
        adapters.write_nerfstudio_transforms(updated, args.output_transforms)

    return adapters.nerfstudio_to_bundle(transforms, *tracks), {}, save


def _open_engine(library: Path | None, backend: BackendKind = BackendKind.HOST) -> NativeEngine:
    if library is not None:
        return engine_v4.load_native_engine_v2(library)
    cuda = backend is BackendKind.CUDA
    build = engine_v4.build_cuda_v4_library if cuda else engine_v4.build_host_v2_library
    with tempfile.TemporaryDirectory() as built:  # a loaded library outlives its file
        return engine_v4.load_native_engine_v2(build(Path(built)))


def _solve(args: Namespace, log: ProblemLog) -> int:
    robust = args.loss, args.huber_delta
    with log.collecting(ProblemKind.USAGE, args.command):
        problem, summary, save = args.load(args)
        initial = oracle.evaluate_objective(problem, *robust).objective
        require(initial < float("inf"), "the initial projection is undefined")
        engine = _open_engine(args.library, args.backend)
    if log:
        return 2
    given = {name: getattr(args, name) for name in _TUNING if getattr(args, name) is not None}
    settings = SolverSettings(args.loss, huber_delta=args.huber_delta, **given)
    failures = ProblemLog()
    with failures.collecting(ProblemKind.MALFORMED, "solver"):
        solution = engine_v4.solve_bundle_f64(problem, settings, engine)
    if failures:
        return _report(failures, 1)
    gradient = oracle.evaluate_normal_gradient(problem, *robust).inf_norm
    converged = solution.gradient_inf_norm <= GRADIENT_TARGET * max(1.0, gradient)
    summary |= {name: getattr(problem, name) for name in _COUNTS}
    summary |= {name: getattr(solution, name) for name in _WORK}
    summary |= {
        "command": args.command,
        "backend": solution.backend.name,  # HOST timings say nothing about a GPU
        "state_sha256": problem_sha256(solution.problem),
        "initial_objective_fp64": initial,
        "objective_fp64": solution.objective,
        "gradient_inf_norm_fp64": solution.gradient_inf_norm,
        "converged": converged,
        "settings": asdict(settings),
    }
    with log.collecting(ProblemKind.USAGE, "output"):
        save(solution.problem)
        _emit(summary, args)
    print(f"{solution.backend.name}: solved in {solution.solve_ms:.1f} ms", file=sys.stderr)
    return 0 if converged else 1


def _emit(document: dict, args: Namespace) -> None:
    text, path = canonical_json(document) + "\n", args.output_summary
    sys.stdout.write(text) if path is None else path.write_text(text)


def _gpu(directory: Path) -> dict:
    status = ctypes.CDLL("libcuda.so.1").cuInit(0)  # fails without a device
    require(status == 0, f"cuInit returned {status}")
    return {"status": "available"}


def _ready(engine: NativeEngine) -> dict:
    return {"status": "symbols ready", "backend": engine.backend.name}  # loading resolves them


def _doctor(args: Namespace, log: ProblemLog) -> int:
    config = native_build.BuildConfig(opt_level=0)
    status = "not available" if shutil.which(config.compiler) is None else "available"
    document = {"command": "doctor", "package_version": PACKAGE_VERSION}
    document["compiler"] = {"name": config.compiler, "status": status}
    probes = {
        # Compiles the device code for each architecture, but runs nothing.
        "cuda_toolkit": lambda new: {
            item.architecture: item.status.name
            for item in native_build.build_cuda_objects(new, config)
        },
        "gpu": _gpu,
        "abi_v1": lambda new: _ready(
            load_native_engine(native_build.build_native_library(new, config))
        ),
        "abi_v2": lambda new: _ready(_open_engine(args.library)),
    }
    for name, probe in probes.items():
        reasons = ProblemLog()
        with reasons.collecting(ProblemKind.UNREADABLE, name), tempfile.TemporaryDirectory() as new:
            document[name] = probe(Path(new))
        if reasons:
            document[name] = {"status": "not available", "reason": reasons[0].detail}
    with log.collecting(ProblemKind.USAGE, "output"):
        _emit(document, args)
    return 0


def _parser() -> _Parser:
    parser = _Parser(prog=f"python -m {__spec__.name}", description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")

    def add(name: str, load: Callable[[Namespace], Loaded] | None, *paths: str) -> _Parser:
        command = commands.add_parser(name)
        command.set_defaults(run=_solve if load else _doctor, load=load)
        for path in ("--library", "--output-summary", *paths):
            command.add_argument(path, type=Path, required=path in _REQUIRED)
        return command

    def choose(command: _Parser, option: str, *kinds: StrEnum) -> None:
        command.add_argument(option, type=type(kinds[0]), choices=kinds, default=kinds[0])

    bal = add("solve-bal", _load_bal, "--output-state")
    colmap = add("solve-colmap", _load_colmap, "--output-dir")
    tracks = "--colmap-model", "--tracks-json"
    nerfstudio = add("solve-nerfstudio", _load_nerfstudio, *tracks, "--output-transforms")
    benchmark = add("benchmark", _load_bal, "--output-state")
    add("doctor", None)
    binary, text, auto = adapters.ColmapFormat
    choose(colmap, "--input-format", auto, binary, text)
    choose(colmap, "--output-format", binary, text)
    benchmark.add_argument("--seed", type=int, default=0)
    for command in (bal, benchmark):
        choose(command, "--sanitize-mode", *engine_v4.SanitizeMode)
    for command in (bal, colmap, nerfstudio, benchmark):
        command.add_argument("input", type=Path, nargs="?" if command is benchmark else None)
        choose(command, "--loss", oracle.LossKind.HUBER, oracle.LossKind.L2)
        command.add_argument("--huber-delta", type=_huber_delta, default=1.0)
        choose(command, "--backend", *BackendKind)
        for name, convert in _TUNING.items():
            command.add_argument(f"--{name.replace('_', '-')}", type=convert)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    log, args = ProblemLog(), None
    with log.collecting(ProblemKind.USAGE, "arguments"):
        args = _parser().parse_args(argv)
        paths = [value.resolve() for value in vars(args).values() if isinstance(value, Path)]
        usable = len({*paths}) == len(paths) and all(path.parent.is_dir() for path in paths)
        require(usable, "a path is used twice or has no parent directory")
    code = 2 if log else args.run(args, log)
    return _report(log, 2) if log else code


if __name__ == "__main__":
    sys.exit(main())
