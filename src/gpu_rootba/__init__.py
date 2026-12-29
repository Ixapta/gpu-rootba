"""Pure-FP32 consumer-GPU bundle adjustment engine and host FP64 oracle."""

import gpu_rootba.adapters as adapters
import gpu_rootba.bench_suite as bench_suite
import gpu_rootba.cli as cli
import gpu_rootba.engine_v4 as engine_v4
import gpu_rootba.native_build as native_build
import gpu_rootba.native_runtime as native_runtime
import gpu_rootba.oracle as oracle
import gpu_rootba.pkg_cli as pkg_cli
import gpu_rootba.problem_io as problem_io
import gpu_rootba.reference_fp32 as reference_fp32
import gpu_rootba.release_repro as release_repro
import gpu_rootba.scene_fixtures as scene_fixtures
import gpu_rootba.sota_contract as sota_contract
import gpu_rootba.v4_cuda_sources as v4_cuda_sources
from gpu_rootba.adapters import (
    ColmapCamera,
    ColmapFormat,
    ColmapImage,
    ColmapModel,
    ColmapPoint3D,
    NerfstudioTransforms,
    bundle_to_colmap,
    colmap_to_bundle,
    nerfstudio_to_bundle,
    read_colmap_binary,
    read_colmap_model,
    read_colmap_text,
    read_nerfstudio_transforms,
    update_nerfstudio_transforms,
    write_colmap_binary,
    write_colmap_text,
    write_nerfstudio_transforms,
)
from gpu_rootba.bench_suite import load_benchmark_manifest
from gpu_rootba.engine_v4 import (
    NativeSolutionV2,
    SanitizationReport,
    SanitizeMode,
    build_cuda_v4_library,
    build_host_v2_library,
    compare_dense_implicit_f64,
    evaluate_bundle_f64,
    load_native_engine_v2,
    sanitize_bal_text,
    solve_bundle_f64,
)
from gpu_rootba.native_runtime import load_native_engine, solve_bundle_native
from gpu_rootba.oracle import evaluate_objective
from gpu_rootba.problem_io import BundleProblem, parse_bal_text, parse_colmap_text
from gpu_rootba.release_repro import (
    REFERENCE_BASELINES,
    RegressionReport,
    VerdictKind,
    check_ptx_f64_clean,
    parse_ptxas_log,
    render_markdown_summary,
    run_repro_benchmark,
    verify_regression_contract,
)
from gpu_rootba.sota_contract import SolverRecord, verify_sota_parity
from gpu_rootba.v4_cuda_sources import (
    V4_CUDA_SOURCE_FILES,
    audit_v4_cuda_sources,
    v4_cuda_manifest,
)

__version__ = "0.1.0"

__all__ = [
    "BundleProblem",
    "SolverRecord",
    "V4_CUDA_SOURCE_FILES",
    "__version__",
    "audit_v4_cuda_sources",
    "bench_suite",
    "cli",
    "evaluate_objective",
    "load_benchmark_manifest",
    "load_native_engine",
    "native_build",
    "native_runtime",
    "oracle",
    "parse_bal_text",
    "parse_colmap_text",
    "problem_io",
    "reference_fp32",
    "scene_fixtures",
    "solve_bundle_native",
    "sota_contract",
    "v4_cuda_manifest",
    "v4_cuda_sources",
    "verify_sota_parity",
    "NativeSolutionV2",
    "SanitizationReport",
    "SanitizeMode",
    "build_cuda_v4_library",
    "build_host_v2_library",
    "compare_dense_implicit_f64",
    "engine_v4",
    "evaluate_bundle_f64",
    "load_native_engine_v2",
    "sanitize_bal_text",
    "solve_bundle_f64",
    "adapters",
    "ColmapCamera",
    "ColmapFormat",
    "ColmapImage",
    "ColmapModel",
    "ColmapPoint3D",
    "NerfstudioTransforms",
    "bundle_to_colmap",
    "colmap_to_bundle",
    "nerfstudio_to_bundle",
    "read_colmap_binary",
    "read_colmap_model",
    "read_colmap_text",
    "read_nerfstudio_transforms",
    "update_nerfstudio_transforms",
    "write_colmap_binary",
    "write_colmap_text",
    "write_nerfstudio_transforms",
    "pkg_cli",
    "release_repro",
    "REFERENCE_BASELINES",
    "RegressionReport",
    "VerdictKind",
    "check_ptx_f64_clean",
    "parse_ptxas_log",
    "render_markdown_summary",
    "run_repro_benchmark",
    "verify_regression_contract",
]
