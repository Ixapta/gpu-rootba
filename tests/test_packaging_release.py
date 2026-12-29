"""Exercise the host self-test and the public ABI from an offline wheel installation."""

import base64
import csv
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from email import message_from_bytes
from hashlib import sha256
from inspect import getsource
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from gpu_rootba import engine_v4, native_build, oracle, problem_io
from gpu_rootba.scene_fixtures import SceneSpec, build_synthetic_scene

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "gpu_rootba"
DIST = f"{PACKAGE}-0.1.0"
NATIVE = ROOT / "native" / "rootba_cuda"


def _offline_environment(tmp_path, context):
    # The checkout reference builder also starts a compiler with inherited cwd and env.
    context.chdir(tmp_path)
    for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONOPTIMIZE"):
        context.delenv(key, raising=False)
    settings = dict(
        HOME=str(tmp_path),
        TMPDIR=str(tmp_path),
        XDG_CACHE_HOME=str(tmp_path / "cache"),
        PIP_CACHE_DIR=str(tmp_path / "pip-cache"),
        UV_CACHE_DIR=str(tmp_path / "uv-cache"),
        PYTHONPYCACHEPREFIX=str(tmp_path / "pycache"),
        CUDA_VISIBLE_DEVICES="",
        PIP_NO_INDEX="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        UV_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
        UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1",
    )
    for key, value in settings.items():
        context.setenv(key, value)


def _run(tmp_path, command, *, timeout=15, **extra):
    env = dict(os.environ, **extra)
    try:
        result = subprocess.run(
            command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"{error}\n{error.stdout!r}\n{error.stderr!r}")
    assert result.returncode == 0, f"{command}\n{result.stdout}\n{result.stderr}"
    return result


def _sanitizers(tmp_path):
    program = tmp_path / "rootba_selftest"
    config = native_build.BuildConfig(opt_level=1)
    sources = [native_build.SELF_TEST_SOURCE, native_build.HOST_SOURCE]
    command = native_build.assemble_compile_command(
        config, native_build.BuildTarget.SANITIZED_PROGRAM, sources, program
    )
    command.extend(["-fno-omit-frame-pointer", "-no-pie"])
    assert sources == [NATIVE / "rootba_selftest.cpp", NATIVE / "rootba_host.cpp"]
    assert config.opt_level == 1
    assert command == [
        "g++", "-std=c++20", f"-O{config.opt_level}", *map(str, sources), "-o", str(program),
        "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-Wpedantic", "-g1",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        "-fno-omit-frame-pointer", "-no-pie",
    ]
    _run(tmp_path, command, timeout=25)
    result = _run(tmp_path, [str(program)])
    assert result.stdout.strip() == "0 failures" and not result.stderr.strip(), result
    return {"exit_code": result.returncode, "failures": int(result.stdout.split()[0])}


def _stage_project(tmp_path):
    modules = list((ROOT / "src" / PACKAGE).glob("*.py"))
    native = [
        p
        for p in NATIVE.iterdir()
        if p.name == "CMakeLists.txt" or p.suffix in {".cu", ".cpp", ".h", ".hpp", ".cuh"}
    ]
    assert (len(modules), len(native)) == (15, 14)
    files = ["pyproject.toml", "setup.py", "MANIFEST.in", "LICENSE", "README.md"]
    for source in [*(ROOT / name for name in files), *modules, *native]:
        target = tmp_path / "project" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    payload = {f"{PACKAGE}/{p.name}": p for p in modules}
    payload.update({f"{PACKAGE}/_native/rootba_cuda/{p.name}": p for p in native})
    return payload


def _build_wheel():
    """Self-contained for the temporary interpreter, which only has bundled pip."""
    import runpy
    import shutil
    import tomllib
    from email.message import Message
    from pathlib import Path

    import pip
    from pip._vendor.distlib.wheel import Wheel

    project_dir = Path.cwd() / "project"
    purelib_dir, dist_dir = Path.cwd() / "purelib", Path.cwd() / "dist"
    project = tomllib.loads((project_dir / "pyproject.toml").read_text("utf-8"))["project"]
    name = project["name"].replace("-", "_")
    package_dir = purelib_dir / name
    package_dir.mkdir(parents=True)
    setup_mod = runpy.run_path(str(project_dir / "setup.py"), run_name="wheel_setup")
    manifest = setup_mod["manifest_includes_all_native_sources"](project_dir)
    native_dir = project_dir / "native" / "rootba_cuda"
    assert set(manifest) == {p.relative_to(project_dir).as_posix() for p in native_dir.iterdir()}
    for source in (project_dir / "src" / name).glob("*.py"):
        shutil.copyfile(source, package_dir / source.name)
    setup_mod["copy_native_sources"](project_dir, package_dir / "_native" / "rootba_cuda")

    info_dir = purelib_dir / f"{name}-{project['version']}.dist-info"
    info_dir.mkdir()
    pkg_info = Message()
    pkg_info["Metadata-Version"] = "2.1"
    pkg_info["Name"] = project["name"]
    pkg_info["Version"] = project["version"]
    pkg_info["Summary"] = project["description"]
    pkg_info["Requires-Python"] = project["requires-python"]
    for dependency in project["dependencies"]:
        pkg_info["Requires-Dist"] = dependency
    pkg_info["Author"] = project["authors"][0]["name"]
    pkg_info["License"] = project["license"]
    pkg_info["License-File"] = "LICENSE"
    (info_dir / "METADATA").write_bytes(pkg_info.as_bytes())
    shutil.copyfile(project_dir / "LICENSE", info_dir / "LICENSE")

    dist_dir.mkdir()
    wheel = Wheel("gpu_rootba-0.1.0")
    wheel.dirname = str(dist_dir)
    wheel.build(
        {"purelib": str(purelib_dir)},
        tags={"pyver": ["py3"], "abi": ["none"], "arch": ["any"]},
    )
    print(f"{Wheel.__module__}.{Wheel.__name__} (pip {pip.__version__})")


def _verify_wheel(wheel, payload):
    info = f"{DIST}.dist-info/"
    required = set(payload) | {info + n for n in ("LICENSE", "METADATA", "WHEEL", "RECORD")}
    with ZipFile(wheel) as archive:
        assert sorted(archive.namelist()) == sorted(required)
        wheel_record = archive.read(info + "RECORD").decode("utf-8")
        rows = list(csv.reader(wheel_record.splitlines()))
        assert sorted(row[0] for row in rows) == sorted(required)
        for path, digest, size in rows:
            data = archive.read(path)
            if path == info + "RECORD":
                assert (digest, size) == ("", "")
            else:
                encoded = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
                assert (digest, size) == ("sha256=" + encoded, str(len(data))), path
            if path in payload:
                assert data == payload[path].read_bytes(), path

        assert archive.read(info + "LICENSE") == (ROOT / "LICENSE").read_bytes()
        pkg_info = message_from_bytes(archive.read(info + "METADATA"))
        assert pkg_info["Name"] == "gpu-rootba"
        assert pkg_info["Version"] == "0.1.0"
        assert pkg_info["Requires-Python"] == ">=3.12"
        assert pkg_info.get_all("Requires-Dist") == ["numpy>=2.0"]
        assert pkg_info["Author"] == "Ixapta"
        assert pkg_info["License"] == "MIT"
        assert pkg_info["License-File"] == "LICENSE"
        manifest_info = message_from_bytes(archive.read(info + "WHEEL"))
        assert manifest_info["Tag"] == "py3-none-any"
        assert manifest_info["Root-Is-Purelib"] == "true"
        assert manifest_info["Generator"].startswith("distlib ")
        return manifest_info["Generator"]


def _install(tmp_path):
    payload = _stage_project(tmp_path)
    tools_dir, site_dir = tmp_path / "tools", tmp_path / "site"
    _run(tmp_path, [sys.executable, "-I", "-B", "-m", "venv", str(tools_dir)])
    tools_python = str(tools_dir / "bin" / "python")
    script = getsource(_build_wheel) + "\n_build_wheel()"
    builder = _run(tmp_path, [tools_python, "-I", "-B", "-c", script]).stdout.strip()
    assert builder == "pip._vendor.distlib.wheel.Wheel (pip 25.0.1)"
    (wheel,) = (tmp_path / "dist").glob("*.whl")
    assert wheel.name == "gpu_rootba-0.1.0-py3-none-any.whl"
    generator = _verify_wheel(wheel, payload)
    assert not site_dir.exists()
    install = [
        tools_python, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
        "--no-cache-dir", "install", "--no-index", "--no-deps", "--no-build-isolation",
        "--no-compile", "--target", str(site_dir), str(wheel),
    ]
    _run(tmp_path, install)
    installer = site_dir / f"{DIST}.dist-info" / "INSTALLER"
    assert installer.read_text("utf-8").strip() == "pip"
    installed = [p for p in (site_dir / PACKAGE).rglob("*") if p.is_file()]
    assert {p.relative_to(site_dir).as_posix() for p in installed} == set(payload)
    for path, source in payload.items():
        assert (site_dir / path).read_bytes() == source.read_bytes(), path
    return {
        "builder": builder,
        "generator": generator,
        "filename": wheel.name,
        "sha256": sha256(wheel.read_bytes()).hexdigest(),
        "native_files": sum(p.parent.name == "rootba_cuda" for p in installed),
        "python_modules": sum(p.suffix == ".py" for p in installed),
    }


def _host_result(directory, first_call):
    """Exercise the same public API against checkout and wheel builds."""
    import math
    import threading

    from gpu_rootba import engine_v4, native_build, oracle
    from gpu_rootba.native_runtime import BackendKind, SolverSettings
    from gpu_rootba.problem_io import problem_sha256
    from gpu_rootba.scene_fixtures import SceneSpec, build_synthetic_scene

    library = directory / "librootba_host_v2.so"
    if first_call is None:
        import pytest

        directory.mkdir()
        config = native_build.BuildConfig(opt_level=1)
        built = engine_v4.build_host_v2_library(directory, config)
        assert built == library
        with pytest.raises(ValueError, match="no native library"):
            engine_v4.load_native_engine_v2(directory / "absent.so")

    engine = engine_v4.load_native_engine_v2(library)
    abi = engine.library.rba_abi_version()
    assert abi == 1 and engine.backend is BackendKind.HOST
    scene = build_synthetic_scene(SceneSpec(seed=1))
    settings = SolverSettings()
    initial = problem_sha256(scene)
    reference = (
        oracle.evaluate_objective(scene).objective,
        oracle.evaluate_normal_gradient(scene).inf_norm,
    )
    evaluations = []
    if first_call is not None:
        first_call.wait()
    for _ in range(1 if first_call is None else 4):
        pair = engine_v4.evaluate_bundle_f64(scene, settings, engine)
        for actual, expected in zip(pair, reference, strict=True):
            assert math.isfinite(actual) and math.isfinite(expected)
            assert abs(actual - expected) <= 1e-5 * abs(expected), (actual, expected)
        assert problem_sha256(scene) == initial
        evaluations.append(pair)

    solution = engine_v4.solve_bundle_f64(scene, settings, engine)
    assert solution.backend is BackendKind.HOST
    assert (solution.bad_obs, solution.jac_masked, solution.peak_vram_bytes) == (0, 0, 0)
    assert 0 <= solution.objective < evaluations[0][0]
    outputs = (solution.gradient_inf_norm, solution.setup_ms, solution.solve_ms)
    assert all(map(math.isfinite, outputs))
    assert problem_sha256(scene) == initial
    return {
        "thread": threading.get_ident(),
        "abi": abi,
        "backend": solution.backend.name,
        "input_sha256": initial,
        "evaluations": evaluations,
        "oracle": reference,
        "solution": {
            "objective": solution.objective,
            "gradient": solution.gradient_inf_norm,
            "sha256": problem_sha256(solution.problem),
            "lm_steps": solution.lm_steps,
            "pcg_iterations": solution.pcg_iterations,
            "operator_applications": solution.operator_applications,
        },
    }


def _checkout_reference(tmp_path):
    # Bound the public builder's internal subprocess, which has no timeout parameter.
    def expired(signum, frame):
        raise TimeoutError("checkout host build or solve timed out")

    previous = signal.signal(signal.SIGALRM, expired)
    timer = signal.setitimer(signal.ITIMER_REAL, 15)
    try:
        return _host_result(tmp_path / "checkout", None)
    finally:
        signal.signal(signal.SIGALRM, previous)
        signal.setitimer(signal.ITIMER_REAL, *timer)


def _installed_probe(first_call):
    from pathlib import Path

    import gpu_rootba as package
    from gpu_rootba import native_build

    site_dir = Path.cwd() / "site"
    origin = Path(package.__file__).resolve()
    assert origin.is_relative_to(site_dir.resolve()), origin
    assert package.__version__ == "0.1.0"
    packaged = site_dir / "gpu_rootba" / "_native" / "rootba_cuda"
    assert native_build.SOURCE_DIRECTORY.resolve() == packaged.resolve()
    assert package.engine_v4.SOURCE_DIRECTORY.resolve() == packaged.resolve()
    result = _host_result(Path.cwd() / "host", first_call)
    return dict(result, origin=str(origin), version=package.__version__)


def _concurrent_probes():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    imports = threading.Barrier(4, timeout=5)
    calls = threading.Barrier(4, timeout=5)

    def worker():
        imports.wait()
        return _installed_probe(calls)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker) for _ in range(4)]
        return [future.result(timeout=10) for future in futures]


def _installed_bridge(tmp_path, input_digest):
    site_dir = tmp_path / "site"
    numpy_site = Path(np.__file__).resolve().parent.parent
    search = os.pathsep.join((str(site_dir), str(numpy_site)))

    # Send only the probe functions. Neither child imports the checkout or this test module.
    helpers = getsource(_host_result), getsource(_installed_probe)

    def probe(script):
        source = "\n".join(("import json", *helpers, script))
        command = [sys.executable, "-B", "-P", "-S", "-c", source]
        result = _run(tmp_path, command, PYTHONPATH=search)
        return json.loads(result.stdout)

    checkout = _checkout_reference(tmp_path)
    serial = probe("print(json.dumps(_installed_probe(None), allow_nan=False))")
    workers = probe(
        getsource(_concurrent_probes) + "\nprint(json.dumps(_concurrent_probes(), allow_nan=False))"
    )
    assert serial["input_sha256"] == input_digest
    (reference,) = serial["evaluations"]
    assert len(workers) == len({w["thread"] for w in workers}) == 4
    for worker in workers:
        assert worker["origin"] == serial["origin"]
        assert len(worker["evaluations"]) == 4
    for result in [checkout, *workers]:
        for key in ("abi", "backend", "input_sha256", "solution"):
            assert result[key] == serial[key], key
        for pair in result["evaluations"]:
            assert pair == pytest.approx(reference, rel=1e-5, abs=0)
    return {
        "serial": serial,
        "initial_objective": reference[0],
        "solved_objective": serial["solution"]["objective"],
        "worker_count": len(workers),
        "worker_threads": [w["thread"] for w in workers],
        "evaluation_count": sum(len(w["evaluations"]) for w in workers),
        "solved_state_digests": [w["solution"]["sha256"] for w in workers],
    }


def _replace_fields(lines, row, start, *values):
    fields = lines[row].split()
    fields[start : start + len(values)] = map(str, values)
    return "\n".join([*lines[:row], " ".join(fields), *lines[row + 1 :], ""])


def _malformed_bal(lines, seed):
    rng = random.Random(seed)
    cameras, points, count = map(int, lines[0].split())
    camera_start = 1 + count
    point_start = camera_start + 9 * cameras
    rows = rng.sample(range(1, count + 1), 8)
    cuts = rng.sample(range(1, 3 * points + 1), 8)
    coordinates = rng.sample(range(point_start, len(lines)), 8)
    for i, row in enumerate(rows):
        yield "header", _replace_fields(lines, 0, i % 3, -i)
        yield "truncated", "\n".join(lines[:-cuts[i]]) + "\n"
        index = i % 2
        fractional = lines[row].split()[index] + ".5"
        yield "fractional_index", _replace_fields(lines, row, index, fractional)
        invalid = (cameras, points)[index] if i % 4 < 2 else -1
        yield "index_range", _replace_fields(lines, row, index, invalid)
        other = row % count + 1
        yield "duplicate_pair", _replace_fields(lines, row, 0, *lines[other].split()[:2])
        yield "nan_observation", _replace_fields(lines, row, rng.choice([2, 3]), "nan")
        yield "infinite_point", _replace_fields(lines, coordinates[i], 0, "inf")
        focal = camera_start + 9 * rng.randrange(cameras) + 6
        yield "nonpositive_focal", _replace_fields(lines, focal, 0, -i)


def _counts(problem):
    return [problem.camera_count, problem.point_count, problem.observation_count]


def _check_bal():
    scene = build_synthetic_scene(SceneSpec(seed=1))
    clean = problem_io.write_bal_text(scene)
    strict = engine_v4.SanitizeMode.STRICT
    validated, report = engine_v4.sanitize_bal_text(clean, strict)
    assert report == engine_v4.SanitizationReport(strict)
    digest = problem_io.problem_sha256(scene)
    for problem in (problem_io.parse_bal_text(clean), validated):
        assert _counts(problem) == [6, 40, 160]
        assert problem_io.problem_sha256(problem) == digest

    lines = clean.splitlines()
    seed = 808
    cases = list(_malformed_bal(lines, seed))
    assert cases == list(_malformed_bal(lines, seed))
    assert len(cases) == len({text for _, text in cases}) == 64
    categories = (
        "header", "truncated", "fractional_index", "index_range", "duplicate_pair",
        "nan_observation", "infinite_point", "nonpositive_focal",
    )
    parsed, sanitized = Counter(), Counter()
    for category, text in cases:
        with pytest.raises(ValueError):
            problem_io.parse_bal_text(text)
        parsed[category] += 1
        with pytest.raises(ValueError):
            engine_v4.sanitize_bal_text(text, strict)
        sanitized[category] += 1
    assert parsed == sanitized == dict.fromkeys(categories, 8)

    focal = 1 + scene.observation_count + 6
    damaged = _replace_fields(lines, focal, 0, "nan")
    with pytest.raises(ValueError):
        engine_v4.sanitize_bal_text(damaged, strict)
    with pytest.raises(ValueError, match="absurd focal length"):
        engine_v4.sanitize_bal_text(_replace_fields(lines, focal, 0, "2e6"), strict)
    mode = engine_v4.SanitizeMode.FILTER_INVALID_CAMERAS
    filtered, report = engine_v4.sanitize_bal_text(damaged, mode)
    assert report == engine_v4.SanitizationReport(mode, 1, 14, 0)
    assert _counts(filtered) == [5, 40, 146]
    kept = scene.camera_index != 0
    for actual, expected in (
        (filtered.cameras, scene.cameras[1:]),
        (filtered.points, scene.points),
        (filtered.observations, scene.observations[kept]),
        (filtered.camera_index, scene.camera_index[kept] - 1),
        (filtered.point_index, scene.point_index[kept]),
    ):
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, expected, strict=True)

    zero_depth = problem_io.parse_bal_text("1 1 1\n0 0 0 0\n0 0 0 0 0 0 1 0 0\n0 0 0\n")
    objective = oracle.evaluate_objective(zero_depth).objective
    assert objective == math.inf
    return {
        "seed": seed, "round_trip_sha256": digest,
        "parse_rejections": dict(parsed), "strict_rejections": dict(sanitized),
        "filter": asdict(report), "remaining": _counts(filtered),
        "zero_depth": str(objective),
    }


def test_packaging_release(tmp_path):
    with pytest.MonkeyPatch.context() as context:
        _offline_environment(tmp_path, context)
        sanitizer = _sanitizers(tmp_path)
        wheel = _install(tmp_path)
        bal = _check_bal()
        bridge = _installed_bridge(tmp_path, bal["round_trip_sha256"])
    witness = {"sanitizer": sanitizer, "wheel": wheel, "bal": bal, "bridge": bridge}
    assert not (tmp_path / "packaging_release_witness.json").exists()
    (tmp_path / "packaging_release_witness.json").write_text(
        json.dumps(witness, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    recorded = json.loads((tmp_path / "packaging_release_witness.json").read_text("utf-8"))
    assert recorded == witness
