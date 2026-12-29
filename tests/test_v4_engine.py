import numpy as np
import pytest

import gpu_rootba as package
import gpu_rootba.engine_v4 as v4
import gpu_rootba.native_runtime as native
import gpu_rootba.oracle as oracle
from gpu_rootba.native_build import BuildConfig, build_native_library
from gpu_rootba.problem_io import BundleProblem, write_bal_text
from gpu_rootba.reference_fp32 import PreconditionerKind
from gpu_rootba.scene_fixtures import SceneSpec, build_synthetic_scene

SCENE = build_synthetic_scene(SceneSpec(seed=1))
OUTLIERS = build_synthetic_scene(SceneSpec(8, 60, 5, 0.3, 0.5, 0.05, seed=8))
# At ten times this offset, rounding a solution to FP64 alone leaves |J^T r|_inf > 1e-3.
FAR = np.array([4e4, -5e5, 300.0])
SETTINGS = list(map(native.SolverSettings, oracle.LossKind, PreconditionerKind))


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    directory = tmp_path_factory.mktemp("host_v2")
    return v4.load_native_engine_v2(v4.build_host_v2_library(directory, BuildConfig(opt_level=1)))


def test_loader_accepts_only_abi_v2(engine, tmp_path):
    assert engine.library.rba_abi_version() == 1
    assert engine.backend is native.BackendKind.HOST
    assert package.engine_v4 is v4 and package.solve_bundle_f64 is v4.solve_bundle_f64
    with pytest.raises(ValueError, match="no native library"):
        v4.load_native_engine_v2(tmp_path / "absent.so")
    v1_only = build_native_library(tmp_path, BuildConfig(opt_level=0))
    with pytest.raises(ValueError, match="missing ABI v2 symbol rba_evaluate_f64"):
        v4.load_native_engine_v2(v1_only)


@pytest.mark.parametrize("settings", SETTINGS)
@pytest.mark.parametrize("offset", [0.0 * FAR, FAR])
@pytest.mark.parametrize("scene", [SCENE, OUTLIERS])
def test_host_engine_matches_the_fp64_oracle(engine, scene, offset, settings):
    problem = v4._move_origin(scene, offset)
    expected = oracle.evaluate_objective(problem, settings.loss).objective
    initial = oracle.evaluate_normal_gradient(problem, settings.loss).inf_norm
    objective, gradient = v4.evaluate_bundle_f64(problem, settings, engine)
    assert abs(objective - expected) < 1e-5 * expected
    assert abs(gradient - initial) < 1e-5 * initial

    # Separate operators round differently; an aliased one would agree exactly.
    x = np.random.default_rng(0).normal(size=problem.cameras.size)
    assert 0.0 < v4.compare_dense_implicit_f64(problem, settings, engine, x) < 1e-5

    solution, again = (v4.solve_bundle_f64(problem, settings, engine) for _ in range(2))
    assert again.problem.cameras.tobytes() == solution.problem.cameras.tobytes()
    assert again.problem.points.tobytes() == solution.problem.points.tobytes()
    assert (again.lm_steps, again.pcg_iterations) == (solution.lm_steps, solution.pcg_iterations)
    reference = oracle.solve_reference_fp64(scene, settings.loss).objective
    assert abs(solution.objective - reference) < 1e-4 * reference
    assert solution.gradient_inf_norm <= 1e-3 < initial  # absolute
    assert solution.stop_reason is native.StopReason.GRADIENT
    assert (solution.bad_obs, solution.jac_masked, solution.peak_vram_bytes) == (0, 0, 0)
    assert solution.used_dense_schur is True and solution.backend is native.BackendKind.HOST


def test_input_beyond_fp32_is_an_error(engine):
    huge = SCENE.with_state(SCENE.cameras, 1e39 * SCENE.points)
    with pytest.raises(ValueError, match="NON_FINITE_INPUT"):
        v4.evaluate_bundle_f64(huge, SETTINGS[0], engine)


def test_sanitizer_filters_before_validation(engine):
    # Cameras 1 and 5 are bad, and only they see point 0.
    cameras = np.insert(SCENE.cameras, [1, 4], SCENE.cameras[:2], axis=0)
    cameras[[1, 5], 6] = 777.0, 2e6
    raw = BundleProblem(
        cameras,
        np.insert(SCENE.points, 0, 9.0, axis=0),
        np.append([1, 5, 1], np.array([0, 2, 3, 4, 6, 7])[SCENE.camera_index]),
        np.append([0, 0, 3], SCENE.point_index + 1),
        np.append(np.ones((3, 2)), SCENE.observations, axis=0),
    )
    absurd, clean = write_bal_text(raw), write_bal_text(SCENE)
    strict, filtering = v4.SanitizeMode
    with pytest.raises(ValueError, match="absurd focal length"):
        v4.sanitize_bal_text(absurd, strict)
    problem, report = v4.sanitize_bal_text(clean, strict)
    assert (write_bal_text(problem), report) == (clean, v4.SanitizationReport(strict, 0, 0, 0))

    for focal in ("0.0", "-500.0", "nan"):
        text = absurd.replace("777.0", focal)
        with pytest.raises(ValueError, match="must be positive|non-finite"):
            v4.sanitize_bal_text(text, strict)
        problem, report = v4.sanitize_bal_text(text, filtering)
        assert report == v4.SanitizationReport(filtering, 2, 3, 1)
        assert write_bal_text(problem) == clean
    residuals = [oracle.evaluate_objective(p).residuals for p in (problem, SCENE)]
    assert np.array_equal(*residuals)
    solution = v4.solve_bundle_f64(problem, SETTINGS[0], engine)
    reference = oracle.solve_reference_fp64(SCENE).objective
    assert abs(solution.objective - reference) < 1e-4 * reference
