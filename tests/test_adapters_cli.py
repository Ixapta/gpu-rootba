"""The adapters and the package command line, against pixels projected here."""

import json

import numpy as np
import pytest

import gpu_rootba as pkg
from gpu_rootba import native_build, pkg_cli

LENS = 640.0, 322.75, 228.5, -0.07, 0.013  # f, cx, cy, k1, k2
APPLIED = np.array([[0, 1, 0, 0.5], [1, 0, 0, -2.0], [0, 0, -1, 0.25], [0, 0, 0, 1]])
XYZ = np.random.default_rng(5).uniform([-2.0, -1.5, 4.0], [2.5, 1.0, 9.0], (24, 3))
MOVED = XYZ + np.random.default_rng(1).normal(0.0, 0.02, XYZ.shape)
VIEWS = [  # COLMAP image id, quaternion and translation
    (9, (0.96, 0.1, -0.2, 0.05), (0.3, -0.7, 1.1)),
    (3, (0.99, -0.08, 0.06, -0.1), (-0.6, 0.2, 0.4)),
    (5, (0.97, 0.03, 0.15, 0.2), (0.8, 0.5, 1.9)),
]


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    config = native_build.BuildConfig(opt_level=1)
    return pkg.build_host_v2_library(tmp_path_factory.mktemp("v2"), config)


def _rotate(quaternion, vectors):
    w, *axis = np.array(quaternion) / np.linalg.norm(quaternion)
    half = np.cross(axis, vectors)
    return vectors + 2.0 * (w * half + np.cross(axis, half))


def _pixels(quaternion, translation):
    x, y, z = (_rotate(quaternion, XYZ) + translation).T
    focal, cx, cy, k1, k2 = LENS
    r2 = (x**2 + y**2) / z**2
    scale = focal * (1.0 + k1 * r2 + k2 * r2**2) / z
    return np.column_stack([cx + scale * x, cy + scale * y])


def _model(points=XYZ):
    """The images share one camera, and each has an unmatched keypoint first."""
    images = []
    for key, turn, move in VIEWS:
        matched = [(u, v, 100 + i) for i, (u, v) in enumerate(_pixels(turn, move).tolist())]
        keypoints = (1.5, 0.1, -1), *matched
        images.append(pkg.ColmapImage(key, turn, move, 7, f"left cam/{key} é.png", keypoints))
    landmarks = []
    for i, xyz in enumerate(points.tolist()):
        track = tuple((view[0], i + 1) for view in VIEWS)
        landmarks.append(pkg.ColmapPoint3D(100 + i, tuple(xyz), (i, 255, 7), i / 3, track))
    shared, unused = ("RADIAL", 640, 480, LENS), ("PINHOLE", 8, 6, (5.0,) * 4)
    cameras = pkg.ColmapCamera(7, *shared), pkg.ColmapCamera(2, *unused)
    return pkg.ColmapModel(cameras, tuple(images), tuple(landmarks))


def _transforms(**changes):
    frames = []
    for key, turn, move in VIEWS:
        pose = np.eye(4)
        pose[:3] = np.column_stack([_rotate(turn, np.eye(3)).T, move])
        stored = APPLIED @ np.linalg.inv(pose) @ np.diag([1, -1, -1, 1])
        path = f"images/left cam/{key} é.png"
        frames.append({"file_path": path, "transform_matrix": stored.tolist()})
    document = dict(zip(("fl_x", "cx", "cy", "k1", "k2"), LENS, strict=True), fl_y=LENS[0], p1=0.0)
    document |= {"applied_transform": APPLIED[:3].tolist(), "frames": frames}
    return pkg.NerfstudioTransforms(document | changes)


def _tracks():
    pixels = np.concatenate([_pixels(turn, move) for _, turn, move in VIEWS])
    return XYZ, pixels, *np.divmod(np.arange(len(pixels)), len(XYZ))


def _error(problem):
    return np.abs(pkg.evaluate_objective(problem).residuals).max() / LENS[0]


def _run(capsys, *arguments):
    code = pkg_cli.main([str(item) for item in arguments])
    out, err = capsys.readouterr()
    return code, json.loads(out or "{}"), err


def test_colmap_round_trips_are_lossless(tmp_path):
    model, again = _model(), tmp_path / "again"
    again.mkdir()
    pkg.write_colmap_binary(model, tmp_path)
    pkg.write_colmap_text(model, tmp_path)
    assert pkg.read_colmap_binary(tmp_path) == pkg.read_colmap_text(tmp_path) == model
    pkg.write_colmap_binary(pkg.read_colmap_text(tmp_path), again)
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        assert (again / name).read_bytes() == (tmp_path / name).read_bytes()
    images = (tmp_path / "images.bin").read_bytes()
    assert images[72:].startswith("left cam/9 é.png\0".encode())
    assert images.count(b"\xff" * 8) == len(VIEWS)  # 2^64 - 1
    assert "\n1.5 0.1 -1 " in (tmp_path / "images.txt").read_text()
    (again / "images.bin").write_bytes(images[:-1])
    with pytest.raises(ValueError, match="truncated"):
        pkg.read_colmap_binary(again)


def test_both_formats_reproject_to_the_exact_pixels():
    from_colmap = pkg.colmap_to_bundle(_model())
    from_nerfstudio = pkg.nerfstudio_to_bundle(_transforms(), *_tracks())
    assert max(_error(from_colmap), _error(from_nerfstudio)) < 1e-12
    np.testing.assert_allclose(from_nerfstudio.cameras[[1, 2, 0]], from_colmap.cameras, atol=1e-12)


@pytest.mark.parametrize(
    "changes",
    [{"p1": 1e-3}, {"p2": -1e-3}, {"fl_x": 641.0}, {"fl_x": -9.0, "fl_y": -9.0}, {"cx": np.inf}],
)
def test_unsupported_nerfstudio_intrinsics_are_rejected(changes):
    with pytest.raises(ValueError, match="non-zero p|equal and positive|finite"):
        _transforms(**changes)


def test_unsupported_colmap_models_and_duplicates_are_rejected(tmp_path):
    pkg.write_colmap_binary(_model(), tmp_path)
    cameras = bytearray((tmp_path / "cameras.bin").read_bytes())
    for model_id in (4, 99):  # OPENCV and an unknown one
        cameras[12] = model_id
        (tmp_path / "cameras.bin").write_bytes(cameras)
        with pytest.raises(ValueError, match=f"model id {model_id}"):
            pkg.read_colmap_binary(tmp_path)
    xyz, pixels, views, landmarks = _tracks()
    landmarks[1] = landmarks[0]
    with pytest.raises(ValueError, match="duplicate observation"):
        pkg.nerfstudio_to_bundle(_transforms(), xyz, pixels, views, landmarks)


def test_refined_states_return_to_both_formats(tmp_path):
    model, transforms, path = _model(), _transforms(), tmp_path / "transforms.json"
    change = np.random.default_rng(2).normal(0.0, 1e-3, (len(VIEWS), 9))
    problem = pkg.colmap_to_bundle(model)
    refined = problem.with_state(problem.cameras + change, MOVED)
    updated = pkg.bundle_to_colmap(model, refined)
    assert [(item.image_id, item.camera_id) for item in updated.images] == [(9, 7), (3, 8), (5, 9)]
    again = pkg.colmap_to_bundle(updated)
    np.testing.assert_allclose(again.cameras, refined.cameras, atol=1e-12)
    np.testing.assert_array_equal(again.points, MOVED)

    problem = pkg.nerfstudio_to_bundle(transforms, *_tracks())
    refined = problem.with_state(problem.cameras + change, XYZ)
    pkg.write_nerfstudio_transforms(pkg.update_nerfstudio_transforms(transforms, refined), path)
    again = pkg.nerfstudio_to_bundle(pkg.read_nerfstudio_transforms(path), *_tracks())
    np.testing.assert_allclose(again.cameras, refined.cameras, atol=1e-12)


def test_solve_bal_and_benchmark(tmp_path, capsys, library):
    source, state = tmp_path / "scene.txt", tmp_path / "refined.txt"
    source.write_text(pkg.problem_io.write_bal_text(pkg.colmap_to_bundle(_model(MOVED))))
    options = "--library", library, "--sanitize-mode", "filter_invalid_cameras"
    code, summary, _ = _run(capsys, "solve-bal", source, *options, "--output-state", state)
    assert code == 0 and summary["converged"]
    refined = pkg.evaluate_objective(pkg.parse_bal_text(state.read_text()), "huber", 1.0)
    assert refined.objective == summary["objective_fp64"] < 1e-6 < summary["initial_objective_fp64"]
    code, summary, _ = _run(capsys, "benchmark", "--library", library)
    assert code == 0 and summary["backend"] == "HOST"
    assert _run(capsys, "benchmark", "--library", library)[1] == summary


@pytest.mark.parametrize("layout", ["binary", "text"])
def test_solve_colmap(tmp_path, capsys, library, layout):
    pkg.write_colmap_text(_model(MOVED), tmp_path)
    options = "--output-format", layout, "--output-dir", tmp_path / "out", "--library", library
    code, summary, _ = _run(capsys, "solve-colmap", tmp_path, *options)
    assert code == 0 and summary["converged"]
    assert _error(pkg.colmap_to_bundle(pkg.read_colmap_model(tmp_path / "out", layout))) < 1e-6


def test_solve_nerfstudio_needs_tracks(tmp_path, capsys, library):
    source, tracks, result = (tmp_path / name for name in ("in.json", "tracks.json", "out.json"))
    pkg.write_nerfstudio_transforms(_transforms(), source)
    pkg.write_colmap_binary(_model(MOVED), tmp_path)
    names = "points", "observations", "camera_index", "point_index"
    lists = [array.tolist() for array in (MOVED, *_tracks()[1:])]
    tracks.write_text(json.dumps(dict(zip(names, lists, strict=True))))
    command = "solve-nerfstudio", source, "--output-transforms", result, "--library", library
    code, summary, err = _run(capsys, *command)
    assert code == 2 and "--colmap-model" in err and not result.exists()
    for option in (("--colmap-model", tmp_path), ("--tracks-json", tracks)):
        code, summary, _ = _run(capsys, *command, *option)
        assert code == 0 and summary["objective_fp64"] < 1e-6 < summary["initial_objective_fp64"]
        assert pkg.read_nerfstudio_transforms(result) != _transforms()


def test_doctor_is_truthful(tmp_path, capsys, library, monkeypatch):
    kernel = tmp_path / "small.cu"
    kernel.write_text("__global__ void probe(int *value) { *value += 1; }\n")
    monkeypatch.setattr(native_build, "CUDA_SOURCE", kernel)  # the real one takes seconds
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # hides any GPU from the driver
    code, report, _ = _run(capsys, "doctor", "--library", library)
    assert code == 0 and report["gpu"]["status"] == "not available"
    assert report["package_version"] == pkg.__version__
    assert report["compiler"]["status"] == "available"
    assert report["abi_v1"] == report["abi_v2"] == {"backend": "HOST", "status": "symbols ready"}


@pytest.mark.parametrize(
    "arguments",
    [
        "",
        "solve-bal absent.txt",
        "solve-bal pyproject.toml",
        "solve-bal pyproject.toml --output-state pyproject.toml",
        "solve-colmap src --output-dir absent/out",
        "benchmark --seed -1",
    ],
)
def test_invalid_input_exits_2_without_a_traceback(capsys, arguments):
    code, summary, err = _run(capsys, *arguments.split())
    assert (code, summary) == (2, {}) and err.startswith("error: ")
