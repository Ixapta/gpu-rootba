"""Builds the native engine. No option may change a value: error-free transforms rely on it."""

import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

from gpu_rootba.problem_io import require


def _resolve_source_directory(module_file: Path | str | None = None) -> Path:
    """The sources of the checkout or, in an installed wheel, the copy inside the package."""
    origin = Path(__file__ if module_file is None else module_file).resolve()
    candidates = [origin.parent / "_native" / "rootba_cuda"]
    if len(origin.parents) > 2:
        candidates.insert(0, origin.parents[2] / "native" / "rootba_cuda")
    present = [path for path in candidates if (path / "rootba_host_v2.cpp").is_file()]
    return [*present, *candidates][0]


SOURCE_DIRECTORY = _resolve_source_directory()
HOST_SOURCE = SOURCE_DIRECTORY / "rootba_host.cpp"
SELF_TEST_SOURCE = SOURCE_DIRECTORY / "rootba_selftest.cpp"
CUDA_SOURCE = SOURCE_DIRECTORY / "rootba_cuda.cu"
CUDA_ARCHITECTURES = ("sm_86", "sm_89", "sm_120")
_STRICT = ("-Wall", "-Wextra", "-Werror", "-ffp-contract=off")

BuildTarget = StrEnum("BuildTarget", "HOST_LIBRARY SANITIZED_PROGRAM CUDA_OBJECT")
# Only COMPILED is a pass.
ToolchainStatus = StrEnum("ToolchainStatus", "TOOLKIT_ABSENT ARCH_UNSUPPORTED COMPILED")


@dataclass(frozen=True)
class BuildConfig:
    opt_level: int = 2
    compiler: str = "g++"
    nvcc: str = "nvcc"

    def __post_init__(self) -> None:
        valid = type(self.opt_level) is int and 0 <= self.opt_level <= 3
        require(valid, "opt_level must be an integer from 0 to 3")


class CudaObject(NamedTuple):
    architecture: str
    status: ToolchainStatus
    path: Path | None = None  # one object for all architectures


class SanitizerReport(NamedTuple):
    exit_code: int
    findings: list[str]
    output: str


def assemble_compile_command(
    config: BuildConfig,
    target: BuildTarget,
    sources: Sequence[Path],
    output: Path,
    architectures: Sequence[str] = CUDA_ARCHITECTURES,
) -> list[str]:
    common = ["-std=c++20", f"-O{config.opt_level}", *map(str, sources), "-o", str(output)]
    if target is BuildTarget.CUDA_OBJECT:
        host = "-Xcompiler=" + ",".join((*_STRICT, "-fPIC"))
        device = [
            f"-gencode=arch={name.replace('sm', 'compute')},code={name}" for name in architectures
        ]
        # nvcc applies its own level to host code only.
        device += [f"-X{tool}=-O{config.opt_level}" for tool in ("cicc", "ptxas")]
        device += [f"--threads={len(architectures)}", "-fmad=false", "-Werror=all-warnings", host]
        return [config.nvcc, *common, *device, "--keep", "--keep-dir", str(output.parent), "-c"]
    options = ["-fPIC", "-shared", "-fvisibility=hidden"]
    if target is BuildTarget.SANITIZED_PROGRAM:
        options = ["-g1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    return [config.compiler, *common, *_STRICT, "-Wpedantic", *options]


def _run(command: Sequence[str]) -> str:
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(command)}\n{done.stdout}{done.stderr}")
    return done.stdout


def build_native_library(
    directory: Path, config: BuildConfig = BuildConfig(), sources: Sequence[Path] = (HOST_SOURCE,)
) -> Path:
    library = directory / "librootba_host.so"
    _run(assemble_compile_command(config, BuildTarget.HOST_LIBRARY, sources, library))
    return library


def build_cuda_objects(
    directory: Path,
    config: BuildConfig = BuildConfig(),
    architectures: Sequence[str] = CUDA_ARCHITECTURES,
) -> list[CudaObject]:
    """Runs no kernel; RuntimeError if an architecture that nvcc lists fails to compile."""
    search = os.environ.get("PATH", os.defpath) + ":/usr/local/cuda/bin"
    nvcc = shutil.which(config.nvcc, path=search)
    if nvcc is None:
        return [CudaObject(name, ToolchainStatus.TOOLKIT_ABSENT) for name in architectures]
    config = replace(config, nvcc=nvcc)
    listed = _run([nvcc, "--list-gpu-code"]).split()
    supported = [name for name in architectures if name in listed]
    output = directory / "rootba_cuda.o"
    if supported:
        target = BuildTarget.CUDA_OBJECT
        _run(assemble_compile_command(config, target, [CUDA_SOURCE], output, supported))
    built, unknown = (ToolchainStatus.COMPILED, output), (ToolchainStatus.ARCH_UNSUPPORTED,)
    return [CudaObject(name, *(built if name in supported else unknown)) for name in architectures]


def run_sanitizer_gate(
    directory: Path,
    config: BuildConfig = BuildConfig(),
    sources: Sequence[Path] = (SELF_TEST_SOURCE, HOST_SOURCE),
) -> SanitizerReport:
    program = directory.resolve() / "rootba_selftest"
    _run(assemble_compile_command(config, BuildTarget.SANITIZED_PROGRAM, sources, program))
    # Leak detection needs ptrace, which sandboxes deny.
    environment = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    done = subprocess.run([str(program)], capture_output=True, text=True, env=environment)
    output = done.stdout + done.stderr
    findings = [line for line in output.splitlines() if "error: " in line.lower()]
    return SanitizerReport(done.returncode, findings, output)
