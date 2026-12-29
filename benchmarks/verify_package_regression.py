"""Compile the CUDA v4 engine and check the release contract, with ``PYTHONPATH=src``.

The contract is 0 .f64 in the PTX, 0 B of stack and spills in every kernel, and objectives within
1e-4 relative of the host FP64 reference. The GPU is used if there is one. Build products go to a
temporary directory, the JSON report to standard output.
Exit codes: 0 pass, 1 fail, 2 invalid usage or failed build, 3 incomplete as nvcc is absent.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

import gpu_rootba.engine_v4 as engine_v4
import gpu_rootba.native_build as native_build
import gpu_rootba.release_repro as release_repro
from gpu_rootba.bench_suite import ProblemKind, ProblemLog, canonical_json
from gpu_rootba.cli import _Parser, _report
from gpu_rootba.native_build import ToolchainStatus
from gpu_rootba.oracle import LossKind, solve_reference_fp64
from gpu_rootba.pkg_cli import _gpu
from gpu_rootba.problem_io import require
from gpu_rootba.scene_fixtures import SceneSpec, build_synthetic_scene
from gpu_rootba.v4_cuda_sources import V4_CUDA_UNIT

ARCHITECTURE = "sm_86"  # of the recorded baselines


class Outcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    INCOMPLETE = "incomplete"  # nothing failed, but no device code was checked


EXIT_CODES = {Outcome.PASS: 0, Outcome.FAIL: 1, Outcome.INCOMPLETE: 3}


class DeviceBuild(NamedTuple):
    status: ToolchainStatus
    library: Path | None = None
    ptx: str = ""
    log: str = ""


def compile_device_code(directory: Path, compiler: str) -> DeviceBuild:
    search = os.environ.get("PATH", os.defpath) + ":/usr/local/cuda/bin"
    nvcc = shutil.which(compiler, path=search)
    if nvcc is None:
        return DeviceBuild(ToolchainStatus.TOOLKIT_ABSENT)
    library = directory / "librootba_cuda_v4.so"
    command = native_build.assemble_compile_command(
        native_build.BuildConfig(nvcc=nvcc),
        native_build.BuildTarget.CUDA_OBJECT,
        [native_build.SOURCE_DIRECTORY / V4_CUDA_UNIT],
        library,
        [ARCHITECTURE],
    )
    command = [*command[:-1], "-shared", "--ptxas-options=-v"]  # instead of -c; keeps the PTX
    done = subprocess.run(command, capture_output=True, text=True)
    require(done.returncode == 0, f"nvcc failed: {done.stderr[-2000:]}")
    ptx = "\n".join(path.read_text() for path in sorted(directory.glob("*.ptx")))
    return DeviceBuild(ToolchainStatus.COMPILED, library, ptx, done.stdout + done.stderr)


def _objectives(engine: engine_v4.NativeEngine) -> list[dict]:
    """Per loss, the solved and the dense FP64 reference objective of a synthetic scene."""
    problem, rows = build_synthetic_scene(SceneSpec()), []
    for loss in LossKind:
        reference = solve_reference_fp64(problem, loss)
        require(reference.converged, "the FP64 reference did not converge")
        solved = release_repro.run_repro_benchmark(problem, loss, engine, "synthetic-smoke")
        pair = {"solved": solved.objective, "reference": reference.objective}
        gap = release_repro.relative_gap(*pair.values())
        rows.append({"backend": solved.backend, "loss": loss.value, "relative_gap": gap, **pair})
    return rows


def _verify(args: argparse.Namespace, directory: Path) -> tuple[Outcome, dict]:
    build = compile_device_code(directory, args.nvcc)
    host = args.library
    if host is None:
        host = engine_v4.build_host_v2_library(directory)
    rows = _objectives(engine_v4.load_native_engine_v2(host))
    document = {"toolchain": build.status.name, "architecture": ARCHITECTURE}
    document |= {"objectives": rows, "device_code": None, "gpu": "not run"}
    if build.status is not ToolchainStatus.COMPILED:
        close = all(row["relative_gap"] < release_repro.PARITY_TOLERANCE for row in rows)
        return Outcome.INCOMPLETE if close else Outcome.FAIL, document

    absent = ProblemLog()
    with absent.collecting(ProblemKind.UNREADABLE, "no usable GPU"):
        _gpu(directory)
    if absent:
        document["gpu"] = f"not run: {absent[0].detail}"
    else:  # a failure from here on is a failure of the engine
        rows += _objectives(engine_v4.load_native_engine_v2(build.library))
        document["gpu"] = "run"
    reports = [
        release_repro.verify_regression_contract(
            build.ptx, build.log, row["solved"], row["reference"]
        )
        for row in rows
    ]
    ptx, ptxas = reports[0].ptx, reports[0].ptxas
    known = set(ptx.kernels) <= set(ptxas.kernels)
    require(known, "the ptxas log lacks a kernel of the PTX")
    names = "stack_bytes", "spill_store_bytes", "spill_load_bytes"
    device = {name: getattr(ptxas, name) for name in names}
    device |= {"kernels": len(ptx.kernels), "f64_instructions": len(ptx.f64_instructions)}
    failures = {reason.value for report in reports for reason in report.failures}
    document |= {"device_code": device, "failures": sorted(failures)}
    return Outcome.FAIL if failures else Outcome.PASS, document


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nvcc", default="nvcc", help="name or path of the CUDA compiler")
    parser.add_argument("--library", type=Path, help="a built ABI v2 host library")
    log = ProblemLog()
    with log.collecting(ProblemKind.USAGE, "verification"), tempfile.TemporaryDirectory() as new:
        outcome, document = _verify(parser.parse_args(argv), Path(new))
        print(canonical_json(document | {"outcome": outcome.value}))
    return _report(log, 2) if log else EXIT_CODES[outcome]


if __name__ == "__main__":
    sys.exit(main())
