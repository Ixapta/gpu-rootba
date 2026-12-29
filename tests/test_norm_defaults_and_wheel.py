"""Scene normalization, default settings, raw BAL text, wheel contents and solver flags."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import setup

import gpu_rootba.adapters as adapters
import gpu_rootba.engine_v4 as v4
import gpu_rootba.native_build as native_build
import gpu_rootba.native_runtime as native
import gpu_rootba.oracle as oracle
import gpu_rootba.pkg_cli as pkg_cli
from gpu_rootba.bench_suite import COLMAP_FILES
from gpu_rootba.problem_io import BundleProblem, write_bal_text
from gpu_rootba.scene_fixtures import SceneSpec, build_synthetic_scene, write_colmap_text

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native" / "rootba_cuda"
CONFIG = native_build.BuildConfig(opt_level=1)
SCENE = build_synthetic_scene(SceneSpec(seed=1))
OUTLIERS = build_synthetic_scene(SceneSpec(8, 60, 5, 0.3, 0.5, 0.05, seed=8))
SCALE, OFFSET = 40.0, np.array([4e3, -5e4, 300.0])
FILTER = v4.SanitizeMode.FILTER_INVALID_CAMERAS


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return v4.build_host_v2_library(tmp_path_factory.mktemp("v2"), CONFIG)


@pytest.fixture(scope="module")
def engine(library):
    return v4.load_native_engine_v2(library)


@pytest.fixture(scope="module")
def engine_v1(tmp_path_factory):
    path = native_build.build_native_library(tmp_path_factory.mktemp("v1"), CONFIG)
    return native.load_native_engine(path)


def _moved(scene):
    """The scene after X -> SCALE * X + OFFSET, with the same residuals."""
    cameras = scene.cameras.copy()
    cameras[:, 3:6] = SCALE * cameras[:, 3:6] - native._rotate(cameras, OFFSET)
    return scene.with_state(cameras, SCALE * scene.points + OFFSET)


def test_default_solver_settings():
    settings = native.SolverSettings()
    assert (settings.max_lm_steps, settings.pcg_tolerance, settings.power_order) == (60, 1e-2, 0)
    assert (settings.initial_damping, settings.max_pcg_iterations) == (1e-3, 500)
    packed = native.pack_settings(settings)
    assert (packed.max_lm_steps, packed.power_order) == (60, 0)
    assert packed.pcg_tolerance == np.float32(1e-2)


def test_normalization_uses_medians_and_is_undone():
    points = OUTLIERS.points.copy()
    points[:3] *= 1e6  # moves the mean but not the medians
    problem = _moved(OUTLIERS.with_state(OUTLIERS.cameras, points))
    normalized, centre, scale = v4._normalize_scene(problem)
    np.testing.assert_array_equal(centre, np.median(problem.points, axis=0))
    assert abs(np.median(np.linalg.norm(normalized.points, axis=1)) - 1.0) < 1e-12
    np.testing.assert_allclose(np.median(normalized.points, axis=0), 0.0, atol=1e-12)
    restored = v4._denormalize_state(
        problem, normalized.cameras, normalized.points, centre, scale
    )
    np.testing.assert_allclose(restored.points, problem.points, rtol=1e-12)
    np.testing.assert_allclose(restored.cameras, problem.cameras, rtol=1e-9)

    expected = oracle.evaluate_objective(_moved(OUTLIERS)).residuals
    normalized, centre, scale = v4._normalize_scene(_moved(OUTLIERS))
    state = normalized.cameras, normalized.points
    for same in (normalized, v4._denormalize_state(OUTLIERS, *state, centre, scale)):
        residuals = oracle.evaluate_objective(same).residuals
        np.testing.assert_allclose(residuals, expected, atol=1e-6)


@pytest.mark.parametrize("loss", oracle.LossKind)
def test_solution_does_not_depend_on_the_frame(engine, engine_v1, loss, monkeypatch):
    given, call, pack = {}, v4._call, native.pack_problem

    def record_call(engine, name, problem, *rest):
        given[name] = problem
        call(engine, name, problem, *rest)

    def record_pack(problem):
        given["v1"] = problem
        return pack(problem)

    monkeypatch.setattr(v4, "_call", record_call)
    monkeypatch.setattr(native, "pack_problem", record_pack)
    settings, moved = native.SolverSettings(loss), _moved(OUTLIERS)
    base = v4.solve_bundle_f64(OUTLIERS, settings, engine)
    solution = v4.solve_bundle_f64(moved, settings, engine)
    other = native.solve_bundle_native(moved, settings, engine_v1)
    normalized = v4._normalize_scene(moved)[0]
    for problem in (given["v1"], given["rba_solve_f64"]):
        assert np.array_equal(problem.cameras, normalized.cameras)
        assert np.array_equal(problem.points, normalized.points)

    reference = oracle.solve_reference_fp64(OUTLIERS, loss).objective
    for expected in (other.objective, base.objective, reference):
        assert abs(solution.objective - expected) < 1e-4 * expected
    assert solution.objective == oracle.evaluate_objective(solution.problem, loss).objective
    returned = _moved(base.problem)
    np.testing.assert_allclose(solution.problem.points, returned.points, atol=1e-4 * SCALE)
    np.testing.assert_allclose(solution.problem.cameras, returned.cameras, rtol=1e-4, atol=1e-4)

    # The gradient belongs to the caller's scale.
    _, gradient = v4.evaluate_bundle_f64(moved, settings, engine)
    expected = oracle.evaluate_normal_gradient(moved, loss).inf_norm
    assert abs(gradient - expected) < 1e-5 * expected
    centred = moved.points - moved.points.mean(axis=0)
    assert np.array_equal(given["rba_evaluate_f64"].points, centred)


def test_sanitizer_drops_points_with_fewer_than_two_views(engine):
    # Camera 1 is bad. Of the last points one has only its view, one a valid view too, one none.
    last = SCENE.point_count
    raw = BundleProblem(
        np.insert(SCENE.cameras, 1, SCENE.cameras[0], axis=0),
        np.append(SCENE.points, np.full((3, 3), 9.0), axis=0),
        np.append([1, 1, 2, 1], SCENE.camera_index + (SCENE.camera_index > 0)),
        np.append([last, last + 1, last + 1, 0], SCENE.point_index),
        np.append(np.ones((4, 2)), SCENE.observations, axis=0),
    )
    cameras = raw.cameras.copy()
    cameras[1, 6] = 777.0
    text = write_bal_text(raw.with_state(cameras, raw.points))
    for focal in ("nan", "inf", "-1.0", "2e6"):
        problem, report = v4.sanitize_bal_text(text.replace("777.0", focal), FILTER)
        assert report == v4.SanitizationReport(FILTER, 1, 4, 3)
        assert write_bal_text(problem) == write_bal_text(SCENE)
    solution = v4.solve_bundle_f64(problem, native.SolverSettings(), engine)
    reference = oracle.solve_reference_fp64(SCENE).objective
    assert abs(solution.objective - reference) < 1e-4 * reference


@pytest.mark.parametrize("index", ["1_0", "0.5", "nan", "inf", "-1", "1e300", "word"])
def test_sanitizer_rejects_malformed_numbers(index):
    header, first, *rest = write_bal_text(SCENE).splitlines()
    text = "\n".join([header, " ".join([index, *first.split()[1:]]), *rest])
    with pytest.raises(ValueError):
        v4.sanitize_bal_text(text, FILTER)


def test_sanitizer_rejects_malformed_counts():
    clean = write_bal_text(SCENE)
    for text in ("", "6 40", "6 40 160", "0" + clean[1:], "0_" + clean, clean + "1", clean + "x"):
        with pytest.raises(ValueError):
            v4.sanitize_bal_text(text, FILTER)


class _BuildPy:
    """Stands in for the setuptools command, which the tests do not need."""

    def __init__(self, build_lib):
        self.build_lib, self.calls = str(build_lib), 0

    def run(self):
        self.calls += 1

    def get_outputs(self, include_bytecode=1):
        return [f"module {include_bytecode}"]


def test_wheel_contains_every_native_source(tmp_path):
    names = sorted(path.name for path in NATIVE.iterdir())
    assert len(names) == 14 and {"rootba_kernel.hpp", "CMakeLists.txt"} < {*names}
    assert [path.name for path in setup.collect_native_sources(ROOT)] == names
    with pytest.raises(FileNotFoundError):
        setup.collect_native_sources(tmp_path)
    copies = setup.copy_native_sources(ROOT, tmp_path / "a" / "b")
    assert copies == [str(tmp_path / "a" / "b" / name) for name in names]

    site = tmp_path / "build_lib"
    module = site / "gpu_rootba" / "native_build.py"
    packaged = module.parent / "_native" / "rootba_cuda"
    assert native_build._resolve_source_directory(module) != packaged  # nothing is there yet
    command = setup.make_build_py_class(_BuildPy)(site)
    command.run()
    assert command.calls == 1
    outputs = [str(packaged / name) for name in names]
    assert command.get_outputs() == ["module 1", *outputs]
    assert command.get_outputs(include_bytecode=0) == ["module 0", *outputs]
    for name in names:
        assert (packaged / name).read_bytes() == (NATIVE / name).read_bytes()

    assert native_build._resolve_source_directory(module) == packaged.resolve()
    assert native_build._resolve_source_directory() == native_build.SOURCE_DIRECTORY == NATIVE


def test_sdist_manifest_covers_every_native_source(tmp_path):
    names = tuple(sorted(f"native/rootba_cuda/{path.name}" for path in NATIVE.iterdir()))
    assert len(names) == 14
    assert setup.manifest_includes_all_native_sources(ROOT) == names
    text = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert text.splitlines()[0] == "include LICENSE README.md"

    setup.copy_native_sources(ROOT, tmp_path / "native" / "rootba_cuda")
    with pytest.raises(FileNotFoundError):
        setup.manifest_includes_all_native_sources(tmp_path)
    manifest = tmp_path / "MANIFEST.in"
    manifest.write_text("# comment\n\n" + text)
    assert setup.manifest_includes_all_native_sources(tmp_path) == names
    for old, new, message in (
        (" CMakeLists.txt", "", "misses native/rootba_cuda/CMakeLists.txt$"),
        (" *.hpp", "", "misses native/rootba_cuda/rootba_kernel.hpp$"),
        ("native/rootba_cuda", "native/rootba", "misses .*CMakeLists.txt, "),
        ("include LICENSE", "global-exclude *.cu\ninclude LICENSE", "unsupported line"),
    ):
        assert old in text
        manifest.write_text(text.replace(old, new, 1))
        with pytest.raises(ValueError, match=message):
            setup.manifest_includes_all_native_sources(tmp_path)


def _commands(directory):
    """Each solver command with an input that holds SCENE."""
    bal, tracks, frames = (directory / name for name in ("bal.txt", "tracks.json", "frames.json"))
    bal.write_text(write_bal_text(SCENE))
    for name, text in zip(COLMAP_FILES, write_colmap_text(SCENE), strict=True):
        (directory / name).write_text(text)
    lists = dict(points=SCENE.points, observations=SCENE.observations * [1.0, -1.0])
    lists |= dict(camera_index=SCENE.camera_index, point_index=SCENE.point_index)
    tracks.write_text(json.dumps({name: array.tolist() for name, array in lists.items()}))
    frame = {"transform_matrix": np.eye(4).tolist(), "fl_x": 1.0, "fl_y": 1.0}
    document = {"cx": 0.0, "cy": 0.0, "frames": [frame] * SCENE.camera_count}
    empty = adapters.NerfstudioTransforms(document)
    refined = adapters.update_nerfstudio_transforms(empty, SCENE)
    adapters.write_nerfstudio_transforms(refined, frames)
    outputs = "--tracks-json", tracks, "--output-transforms", directory / "refined.json"
    return [
        ("solve-bal", bal),
        ("solve-colmap", directory, "--output-dir", directory / "refined"),
        ("solve-nerfstudio", frames, *outputs),
        ("benchmark", bal),
    ]


def _run(capsys, *arguments):
    code = pkg_cli.main([str(item) for item in arguments])
    return code, *capsys.readouterr()


def test_flags_select_the_backend_and_the_settings(tmp_path, capsys, library, monkeypatch):
    built = []

    def replace_build(kind):
        def build(directory):
            built.append(kind)
            return library

        monkeypatch.setattr(v4, f"build_{kind}_library", build)  # runs no compiler

    replace_build("host_v2")
    replace_build("cuda_v4")
    tuning = dict(max_lm_steps=45, pcg_tolerance=0.005, initial_damping=0.01)
    flags = [f"--{name.replace('_', '-')}={value}" for name, value in tuning.items()]
    default = asdict(native.SolverSettings(oracle.LossKind.HUBER))
    for command in _commands(tmp_path):
        for options, changes, kind in (
            ((), {}, "host_v2"),
            (("--backend", "host", *flags), tuning, "host_v2"),
            (("--backend", "cuda", flags[0]), {"max_lm_steps": 45}, "cuda_v4"),
        ):
            built.clear()
            code, out, _ = _run(capsys, *command, *options)
            assert code == 0 and built == [kind]
            assert json.loads(out)["settings"] == default | changes
        built.clear()
        code, out, _ = _run(capsys, *command, "--library", library, "--max-lm-steps", 1)
        assert (code, built, json.loads(out)["lm_steps"]) == (1, [], 1)


@pytest.mark.parametrize(
    ("option", "values"),
    [
        ("--backend", ("auto", "")),
        ("--max-lm-steps", ("0", "-3", "2.5", "2147483648")),
        ("--pcg-tolerance", ("0", "-0.1", "1", "0.99999999", "nan")),
        ("--initial-damping", ("0", "-1", "1e39", "inf", "nan", "word")),
    ],
)
def test_invalid_flags_exit_2_in_one_line(tmp_path, capsys, option, values):
    for command in _commands(tmp_path):
        for value in values:
            code, out, err = _run(capsys, *command, f"{option}={value}")
            assert (code, out, err.count("\n")) == (2, "", 1)
            assert err.startswith("error: ") and option in err and "Traceback" not in err
