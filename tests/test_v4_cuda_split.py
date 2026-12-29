from __future__ import annotations

import json
import re

import pytest

import gpu_rootba as package
import gpu_rootba.v4_cuda_sources as v4

SOURCES = v4.SOURCE_DIRECTORY
HEADERS = ["float2", "kernels_lin", "kernels_pcg", "device", "driver"]


@pytest.fixture
def copied(tmp_path):
    target = tmp_path / "rootba_cuda"
    target.mkdir()
    for source in SOURCES.iterdir():  # not copytree: it keeps the modes of a read-only checkout
        (target / source.name).write_bytes(source.read_bytes())
    return target


def test_shipped_sources_pass_the_audit():
    assert v4.audit_v4_cuda_sources() == []
    assert len(v4.V4_CUDA_SOURCE_FILES) == len(set(v4.V4_CUDA_SOURCE_FILES)) == 8
    assert all(0 < (SOURCES / name).stat().st_size < 28 * 1024 for name in v4.V4_CUDA_SOURCE_FILES)
    unit = (SOURCES / "rootba_cuda_v4.cu").read_text()
    assert re.findall(r'^#include "rootba_v4_(\w+)\.cuh"$', unit, re.M) == HEADERS
    assert package.v4_cuda_sources is v4
    assert package.audit_v4_cuda_sources is v4.audit_v4_cuda_sources
    assert package.v4_cuda_manifest is v4.v4_cuda_manifest


def test_manifest_depends_on_content_only_and_sees_every_byte(copied, tmp_path):
    shipped = v4.v4_cuda_manifest()
    assert v4.v4_cuda_manifest(copied) == shipped
    assert [record["name"] for record in shipped["files"]] == list(v4.V4_CUDA_SOURCE_FILES)
    digests = {shipped["sha256"]}
    for name in v4.V4_CUDA_SOURCE_FILES:
        data = bytearray((copied / name).read_bytes())
        data[len(data) // 2] ^= 1
        (copied / name).write_bytes(data)
        digests.add(v4.v4_cuda_manifest(copied)["sha256"])
    assert len(digests) == 1 + len(v4.V4_CUDA_SOURCE_FILES)
    (tmp_path / "manifest.json").write_text(json.dumps(v4.v4_cuda_manifest(copied)))


def test_audit_reports_each_defect(copied):
    unit, v1 = copied / "rootba_cuda_v4.cu", copied / "rootba_cuda.cu"
    header, large = copied / "rootba_abi_v2.h", copied / "rootba_v4_driver.cuh"
    first, second = (f'#include "rootba_v4_{name}.cuh"' for name in HEADERS[:2])
    text = unit.read_text()
    unit.write_text(text.replace(first, "@").replace(second, first).replace("@", second))
    v1.write_bytes(v1.read_bytes() + b"\n")
    header.write_text("// " + "/".join(["", "mnt", "data"]) + "\n")
    large.write_bytes(b" " * 28 * 1024)
    (copied / "rootba_v4_device.cuh").unlink()
    findings = v4.audit_v4_cuda_sources(copied)
    assert [finding.split(":")[0] for finding in findings] == [
        "rootba_v4_device.cuh",
        "rootba_v4_driver.cuh",
        "rootba_abi_v2.h",
        "rootba_cuda_v4.cu",
        "rootba_cuda.cu",
    ]
    large.write_bytes(b" " * (28 * 1024 - 1))
    assert len(v4.audit_v4_cuda_sources(copied)) == len(findings) - 1


def test_cmake_builds_v4_only_with_cuda_and_installs_the_abi():
    text = (SOURCES / "CMakeLists.txt").read_text()
    always, conditional = text.split("if(CMAKE_CUDA_COMPILER)\n")
    conditional, after = conditional.split("\nendif()")
    assert "add_library(rootba_host SHARED rootba_host.cpp)" in always
    assert "add_executable(rootba_selftest rootba_selftest.cpp rootba_host.cpp)" in always
    assert "add_library(rootba_cuda SHARED rootba_cuda.cu)" in conditional
    assert "add_library(rootba_cuda_v4 SHARED rootba_cuda_v4.cu)" in conditional
    assert "rootba_cuda_v4" not in always + after
    assert "-fmad=false" in conditional and "-Werror" in conditional
    assert "target_link_libraries" not in text  # v1 and v4 export the same symbols
    assert "include(GNUInstallDirs)" in always
    assert "install(FILES rootba_abi.h rootba_abi_v2.h " in after
    assert "set(ROOTBA_OPT_LEVEL 2 CACHE STRING" in always and '"^[0-3]$"' in always
    assert re.findall(r"-O\S*", text) == ["-O${ROOTBA_OPT_LEVEL})"]
