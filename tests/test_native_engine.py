import re
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import gpu_rootba.native_build as build
import gpu_rootba.native_runtime as native
import gpu_rootba.oracle as oracle
from gpu_rootba.reference_fp32 import PreconditionerKind
from gpu_rootba.scene_fixtures import SceneSpec, build_synthetic_scene

F32, Status, Toolchain = np.float32, native.NativeStatus, build.ToolchainStatus
SETTINGS = native.SolverSettings(qr_block_rows=8, initial_damping=0.01)
# Tracks of 4, 5, 12 and 24 cameras; blocks of 8 rows split the longer ones.
SPECS = [
    SceneSpec(seed=1),
    SceneSpec(8, 60, 5, 0.3, seed=2),
    SceneSpec(12, 50, 12, 1.0, 1.5, 0.05, seed=4),
    SceneSpec(24, 30, 24, 0.8, 0.2, seed=5),
]
SCENES = list(map(build_synthetic_scene, SPECS))
each_scene = pytest.mark.parametrize("scene", SCENES)
each_loss = pytest.mark.parametrize("loss", oracle.LossKind)


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    return native.load_native_engine(build.build_native_library(tmp_path_factory.mktemp("lib")))


def _pointers(*arrays):
    return map(native.float_pointer, arrays)


def _relative(value, expected):
    return np.linalg.norm(value - expected) / np.linalg.norm(expected)


def test_dot2_meets_its_error_bound(engine):
    rng, unit = np.random.default_rng(5), Fraction(1, 2**24)
    for half in (20, 60, 200, 3000):
        a, b = rng.normal(size=(2, half)).astype(F32)
        nudge = (1 + 2.0**-23 * rng.integers(0, 2, half)).astype(F32)
        order = rng.permutation(2 * half)
        x, y = np.append(a, a)[order], np.append(b, -b * nudge)[order]
        pair = np.zeros(2, F32)
        assert engine.library.rba_dot2(*_pointers(x, y), x.size, *_pointers(pair)) == Status.OK
        terms = [Fraction(float(p)) * Fraction(float(q)) for p, q in zip(x, y)]
        exact, magnitude = sum(terms), sum(map(abs, terms))
        assert magnitude > 10**6 * abs(exact)  # ill-conditioned
        gamma = x.size * unit / (1 - x.size * unit)
        error = abs(sum(Fraction(float(part)) for part in pair) - exact)
        assert error <= unit * abs(exact) + gamma**2 * magnitude


@each_scene
def test_marginalization_matches_the_fp64_projector(engine, scene):
    jacobian, _ = oracle.dense_weighted_system(scene)
    for point in range(5):
        rows = jacobian[np.repeat(scene.point_index == point, 2)]
        camera, landmark = np.split(rows, [scene.cameras.size], axis=1)
        landmark = landmark[:, 3 * point :][:, :3].astype(F32)
        camera = (camera / np.maximum(np.linalg.norm(camera, axis=0), 1e-9)).astype(F32)
        q, wide = np.linalg.qr(landmark.astype(float))[0], camera.astype(float)
        expected = wide.T @ (wide - q @ (q.T @ wide))
        for block_rows in (8, 32):
            projected = np.zeros_like(camera)
            arguments = *_pointers(landmark, camera, projected), *camera.shape, block_rows
            assert engine.library.rba_marginalize_landmark(*arguments) == Status.OK
            assert _relative(wide.T @ projected, expected) < 1e-4


@each_loss
@each_scene
def test_evaluation_and_operator_match_fp64(engine, scene, loss):
    scene = scene.with_state(scene.cameras.astype(F32), scene.points.astype(F32))
    packed = native.pack_problem(scene), native.pack_settings(replace(SETTINGS, loss=loss))
    result = np.zeros(2, F32)
    assert engine.library.rba_evaluate(*packed, *_pointers(result)) == Status.OK
    assert _relative(result[0], oracle.evaluate_objective(scene, loss).objective) < 1e-5
    assert _relative(result[1], oracle.evaluate_normal_gradient(scene, loss).inf_norm) < 1e-4

    jacobian, _ = oracle.dense_weighted_system(scene, loss)
    camera, landmark = np.split(jacobian, [scene.cameras.size], axis=1)
    camera = camera / np.linalg.norm(camera, axis=0)
    normal, damping = landmark.T @ landmark, SETTINGS.initial_damping
    normal += damping * np.diag(np.diag(normal))
    x = np.random.default_rng(0).normal(size=scene.cameras.size).astype(F32)
    image = camera @ x
    image -= landmark @ np.linalg.solve(normal, landmark.T @ image)
    expected = camera.T @ image + damping * x
    y, curvature = np.zeros_like(x), np.zeros(1, F32)
    assert engine.library.rba_apply_operator(*packed, *_pointers(x, y, curvature)) == Status.OK
    assert _relative(y, expected) < 1e-5 and _relative(curvature, x @ expected) < 1e-5


@each_loss
@each_scene
def test_solver_reaches_the_fp64_reference(engine, scene, loss):
    reference = oracle.solve_reference_fp64(scene, loss).objective
    initial = oracle.evaluate_normal_gradient(scene, loss).inf_norm
    # FP32 coordinates this far from the origin would lose the geometry.
    offset = np.array([4e5, -5e6, 300.0])
    moved = scene.cameras.copy()
    moved[:, 3:6] -= native._rotate(moved, offset)
    far = scene.with_state(moved, scene.points + offset)
    for kind in PreconditionerKind:
        settings = native.SolverSettings(loss, kind)
        for problem in (scene, far):
            solution = native.solve_bundle_native(problem, settings, engine)
            assert abs(solution.objective - reference) < 1e-4 * reference
            assert solution.gradient_inf_norm <= 1e-3 * initial
            assert solution.operator_applications > solution.pcg_iterations > 0
        again = native.solve_bundle_native(far, settings, engine)
        assert again[1:] == solution[1:]
        assert again.problem.cameras.tobytes() == solution.problem.cameras.tobytes()
        assert again.problem.points.tobytes() == solution.problem.points.tobytes()


def test_invalid_input_is_rejected_before_computation(engine):
    assert engine.backend is native.BackendKind.HOST
    result = np.full(2, -1, F32)

    def status(problem, settings=SETTINGS):
        packed = native.pack_settings(settings)
        code = engine.library.rba_evaluate(problem, packed, *_pointers(result))
        assert result.tolist() == [-1, -1]
        return code

    assert status(None) == Status.NULL_POINTER
    for name, value, expected in [
        ("points", None, Status.NULL_POINTER),
        ("struct_size", 4, Status.STRUCT_SIZE),
        ("point_count", 0, Status.INVALID_COUNT),
        ("camera_count", 2, Status.INDEX_OUT_OF_RANGE),
    ]:
        packed = native.pack_problem(SCENES[0])
        setattr(packed, name, value)
        assert status(packed) == expected
    packed.camera_count = SCENES[0].camera_count
    packed.arrays[0][0][0, 6] = np.nan
    assert status(packed) == Status.NON_FINITE_INPUT
    changes = dict(qr_block_rows=7, power_order=17, max_lm_steps=0, pcg_tolerance=np.nan)
    for name, value in changes.items():
        settings = replace(SETTINGS, **{name: value})
        assert status(packed, settings) == Status.UNSUPPORTED_SETTING
        with pytest.raises(ValueError, match="UNSUPPORTED_SETTING"):
            native.solve_bundle_native(SCENES[0], settings, engine)


def test_missing_or_mismatched_library_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no native library"):
        native.load_native_engine(tmp_path / "absent.so")
    stub = tmp_path / "stub.cpp"
    stub.write_text('extern "C" [[gnu::visibility("default")]] int rba_abi_version() { return 2; }')
    library = build.build_native_library(tmp_path, sources=[stub])
    with pytest.raises(ValueError, match="ABI version 2 instead of 1"):
        native.load_native_engine(library)
    stub.write_text("int broken(int unused) { return 0; }\n")
    with pytest.raises(RuntimeError, match="unused"):  # warnings are errors
        build.build_native_library(tmp_path, sources=[stub])


def test_commands_set_the_level_and_keep_values():
    for level in range(4):
        config = build.BuildConfig(level)
        for target in build.BuildTarget:
            command = build.assemble_compile_command(config, target, [Path("a.cpp")], Path("a"))
            assert [part for part in command if part.startswith("-O")] == [f"-O{level}"]
            text = " ".join(command)
            assert "-std=c++20" in text and "-Werror" in text and "-ffp-contract=off" in text
            assert not re.search("fast|unsafe|associative|reciprocal|finite|-fmad=true", text)
    for level in (-1, 4, 2.0, True, "3"):
        with pytest.raises(ValueError, match="opt_level"):
            build.BuildConfig(level)


def test_self_test_is_clean_under_sanitizers(tmp_path):
    level = build.BuildConfig(1)  # a higher level may optimize a faulty access away
    report = build.run_sanitizer_gate(tmp_path, level)
    assert (report.exit_code, report.findings) == (0, []), report.output
    assert "0 failures" in report.output
    faulty = tmp_path / "faulty.cpp"
    faulty.write_text("int main(int n, char**) { int a[1] = {}; return a[4 * n]; }\n")
    assert build.run_sanitizer_gate(tmp_path, level, sources=[faulty]).findings


def test_cuda_backend_is_fp32_and_reported_truthfully(tmp_path):
    device = build.CUDA_SOURCE.read_text()
    shared = (build.SOURCE_DIRECTORY / "rootba_kernel.hpp").read_text()
    assert '#include "rootba_kernel.hpp"' in device
    code = re.sub("//.*", "", device + shared)
    assert not re.search(r"\bdouble\b|(?<![\w.])\d+(\.\d*(e-?\d+)?|e-?\d+)(?![\w.])", code)

    absent = build.build_cuda_objects(tmp_path, build.BuildConfig(nvcc="no-such-nvcc"))
    assert {item[1:] for item in absent} == {(Toolchain.TOOLKIT_ABSENT, None)}
    names = ("sm_86", "sm_89", "sm_120", "sm_1")
    *reports, unknown = build.build_cuda_objects(tmp_path, build.BuildConfig(1), names)
    assert build.CUDA_ARCHITECTURES == names[:3] == tuple(item.architecture for item in reports)
    absent = unknown.status is Toolchain.TOOLKIT_ABSENT
    assert absent or unknown.status is Toolchain.ARCH_UNSUPPORTED
    assert all((item.status is Toolchain.TOOLKIT_ABSENT) == absent for item in reports)
    paths = [item.path for item in reports if item.status is Toolchain.COMPILED]
    assert all(path.stat().st_size > 0 for path in paths)
    generated = [path.read_text() for path in tmp_path.glob("*.ptx")]
    assert len(generated) == len(list(tmp_path.glob("*.cubin"))) == len(paths)
    assert ".f64" not in "".join(generated)
