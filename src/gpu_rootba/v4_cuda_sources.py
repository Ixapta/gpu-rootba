"""Content manifest and audit of the CUDA v4 engine sources. Runs no compiler."""

import hashlib
import json
import re
from pathlib import Path

from gpu_rootba.native_build import CUDA_SOURCE, SOURCE_DIRECTORY

V4_CUDA_HEADERS = (
    "rootba_v4_float2.cuh",
    "rootba_v4_kernels_lin.cuh",
    "rootba_v4_kernels_pcg.cuh",
    "rootba_v4_device.cuh",
    "rootba_v4_driver.cuh",
)
V4_CUDA_UNIT = "rootba_cuda_v4.cu"
V4_CUDA_SOURCE_FILES = ("rootba_abi_v2.h", *V4_CUDA_HEADERS, V4_CUDA_UNIT, "CMakeLists.txt")
MAX_SOURCE_BYTES = 28 * 1024  # exclusive
V1_CUDA_SHA256 = "73c2bf234d2b0978b4b68387da455d602fa5b3af8a19970996b05cbcd2133f0f"

_HOST_PATH = re.compile(rb"/(?:home|mnt)/")
_LOCAL_INCLUDE = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.MULTILINE)


def _source_root(native_root: Path | str | None) -> Path:
    return SOURCE_DIRECTORY if native_root is None else Path(native_root)


def v4_cuda_manifest(native_root: Path | str | None = None) -> dict[str, object]:
    """One digest per file, in V4_CUDA_SOURCE_FILES order, and one over all the records."""
    root = _source_root(native_root)
    contents = [(name, (root / name).read_bytes()) for name in V4_CUDA_SOURCE_FILES]
    records = [
        {"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in contents
    ]
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return {"files": records, "sha256": hashlib.sha256(canonical).hexdigest()}


def audit_v4_cuda_sources(native_root: Path | str | None = None) -> list[str]:
    """Returns one line per finding; an empty list is a pass."""
    root = _source_root(native_root)
    names = (*V4_CUDA_SOURCE_FILES, CUDA_SOURCE.name)
    found = {name: (root / name).read_bytes() for name in names if (root / name).is_file()}
    findings = [f"{name}: missing" for name in names if name not in found]
    findings += [
        f"{name}: {len(data)} bytes, must be below {MAX_SOURCE_BYTES}"
        for name, data in found.items()
        if len(data) >= MAX_SOURCE_BYTES
    ]
    findings += [f"{name}: host path" for name, data in found.items() if _HOST_PATH.search(data)]
    includes = [name.decode() for name in _LOCAL_INCLUDE.findall(found.get(V4_CUDA_UNIT, b""))]
    if includes != list(V4_CUDA_HEADERS):
        findings.append(f"{V4_CUDA_UNIT}: includes {includes}")
    if hashlib.sha256(found.get(CUDA_SOURCE.name, b"")).hexdigest() != V1_CUDA_SHA256:
        findings.append(f"{CUDA_SOURCE.name}: differs from the v1 engine")
    return findings
