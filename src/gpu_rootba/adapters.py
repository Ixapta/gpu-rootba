"""Lossless COLMAP and Nerfstudio models, and their conversion to BAL problems and back.

COLMAP poses are world-to-camera; ``diag(1, -1, -1)`` turns them into BAL poses. The inverse of a
Nerfstudio pose (OpenGL camera-to-world) is a BAL pose already. A pixel ``(u, v)`` becomes
``(u - cx, cy - v)``. Unsupported input raises ``ValueError``.
"""

import copy
import json
import struct
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import chain
from pathlib import Path

import numpy as np

from gpu_rootba.native_runtime import _rotate
from gpu_rootba.problem_io import (
    _MODEL_LAYOUT,
    Array,
    BundleProblem,
    _data_rows,
    _integer,
    _reals,
    angle_axis_from_quaternion,
    parse_colmap_text,
    problem_sha256,
    quaternion_from_angle_axis,
    require,
)

UNMATCHED = -1  # in text; 2^64 - 1 in binary models
_MODEL_NAMES = tuple(_MODEL_LAYOUT)  # the position is the COLMAP model id
_STEMS = ("cameras", "images", "points3D")
_ZERO_TERMS = "p1", "p2", "k3", "k4", "k5", "k6", "is_fisheye", "distortion_params"
_REFINED = "fl_x", "fl_y", "k1", "k2"
Tracks = tuple[Array, ...]  # the last four arguments of ``nerfstudio_to_bundle``


class ColmapFormat(StrEnum):
    BINARY = "binary"
    TEXT = "text"
    AUTO = "auto"  # binary if both are present, as COLMAP does


def _validate(label: str, bits: int, integers: Sequence[int], reals: Sequence[float]) -> None:
    fits = all(0 <= value < 2**bits for value in integers)
    require(fits and np.isfinite(reals).all(), f"{label}: a number is out of range")


@dataclass(frozen=True)
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: tuple[float, ...]  # in COLMAP order

    def __post_init__(self) -> None:
        label = f"camera {self.camera_id}"
        require(self.model in _MODEL_LAYOUT, f"{label}: unsupported model {self.model}")
        require(len(self.params) == _MODEL_LAYOUT[self.model][0], f"{label}: parameter count")
        _validate(label, 32, (self.camera_id, self.width, self.height), self.params)


@dataclass(frozen=True)
class ColmapImage:
    image_id: int
    quaternion: tuple[float, ...]  # (w, x, y, z), world to camera
    translation: tuple[float, ...]
    camera_id: int
    name: str
    keypoints: tuple[tuple[float, float, int], ...]  # (u, v, point id or UNMATCHED)

    def __post_init__(self) -> None:
        label, pose = f"image {self.image_id}", (*self.quaternion, *self.translation)
        plain = self.name.splitlines() == [self.name.strip()] and "\0" not in self.name
        require(plain and len(pose) == 7, f"{label}: unsupported name or pose")
        pixels = [value for row in self.keypoints for value in row[:2]]
        _validate(label, 32, (self.image_id, self.camera_id), (*pose, *pixels))


@dataclass(frozen=True)
class ColmapPoint3D:
    point_id: int
    xyz: tuple[float, ...]
    rgb: tuple[int, ...]
    error: float  # mean reprojection error in pixels
    track: tuple[tuple[int, int], ...]  # (image id, keypoint position)

    def __post_init__(self) -> None:
        label = f"point {self.point_id}"
        _validate(label, 63, (self.point_id,), (*self.xyz, self.error))
        _validate(label, 8, self.rgb, ())


@dataclass(frozen=True)
class ColmapModel:
    cameras: tuple[ColmapCamera, ...]
    images: tuple[ColmapImage, ...]
    points: tuple[ColmapPoint3D, ...]


class _Records:
    def __init__(self, path: Path) -> None:
        self.name, self.data, self.start = path.name, path.read_bytes(), 0

    def take(self, size: int) -> bytes:
        start, self.start = self.start, self.start + size
        require(0 <= size <= len(self.data) - start, f"{self.name} is truncated")
        return self.data[start : self.start]

    def rows(self, layout: str, count: int) -> Iterator[tuple]:
        return struct.iter_unpack(f"<{layout}", self.take(count * struct.calcsize(f"<{layout}")))

    def row(self, layout: str) -> tuple:
        return next(self.rows(layout, 1))


def _paths(directory: Path, suffix: str) -> list[Path]:
    return [Path(directory) / f"{stem}.{suffix}" for stem in _STEMS]


def read_colmap_binary(directory: Path) -> ColmapModel:
    views, shots, landmarks = map(_Records, _paths(directory, "bin"))
    cameras, images, points = [], [], []
    for _ in range(*views.row("Q")):
        camera_id, model_id, *size = views.row("IiQQ")
        supported = 0 <= model_id < len(_MODEL_NAMES)
        require(supported, f"camera {camera_id}: unsupported COLMAP model id {model_id}")
        model = _MODEL_NAMES[model_id]
        params = views.row(f"{_MODEL_LAYOUT[model][0]}d")
        cameras.append(ColmapCamera(camera_id, model, *size, params))
    for _ in range(*shots.row("Q")):
        row = shots.row("I7dI")
        name = shots.take(shots.data.find(b"\0", shots.start) + 1 - shots.start)[:-1].decode()
        keypoints = shots.rows("ddq", *shots.row("Q"))  # signed: 2^64 - 1 is UNMATCHED
        images.append(ColmapImage(row[0], row[1:5], row[5:8], row[8], name, tuple(keypoints)))
    for _ in range(*landmarks.row("Q")):
        row = landmarks.row("Q3d3BdQ")
        track = tuple(landmarks.rows("II", row[8]))
        points.append(ColmapPoint3D(row[0], row[1:4], row[4:7], row[7], track))
    return ColmapModel(tuple(cameras), tuple(images), tuple(points))


def read_colmap_text(directory: Path) -> ColmapModel:
    texts = [path.read_text(encoding="utf-8") for path in _paths(directory, "txt")]
    cameras, images, points = [], [], []
    for row in _data_rows(texts[0]):
        require(len(row) > 4, "malformed COLMAP camera line")
        size = map(_integer, row[2:4])
        cameras.append(ColmapCamera(_integer(row[0]), row[1], *size, tuple(_reals(row[4:]))))
    lines = iter(texts[1].splitlines())
    for line in lines:
        head = line.split(None, 9)
        if not head or head[0].startswith("#"):
            continue
        fields = next(lines, "missing").split()
        require(len(head) == 10 and len(fields) % 3 == 0, "malformed COLMAP image entry")
        pose, camera_id = tuple(_reals(head[1:8])), _integer(head[8])
        columns = _reals(fields[::3]), _reals(fields[1::3]), map(_integer, fields[2::3])
        view = pose[:4], pose[4:], camera_id, head[9].rstrip(), tuple(zip(*columns, strict=True))
        images.append(ColmapImage(_integer(head[0]), *view))
    for row in _data_rows(texts[2]):
        require(len(row) >= 8 and len(row) % 2 == 0, "malformed COLMAP point line")
        point_id, *rgb = map(_integer, (row[0], *row[4:7]))
        *xyz, error = _reals([*row[1:4], row[7]])
        links = map(_integer, row[8:])
        track = tuple(zip(links, links, strict=True))
        points.append(ColmapPoint3D(point_id, tuple(xyz), tuple(rgb), error, track))
    return ColmapModel(tuple(cameras), tuple(images), tuple(points))


def _flat_rows(model: ColmapModel) -> tuple[list[list], list[list], list[list]]:
    images = []
    for item in model.images:
        pose = *item.quaternion, *item.translation
        images.append([item.image_id, *pose, item.camera_id, item.name])
        images.append([*chain(*item.keypoints)])
    cameras = [[c.camera_id, c.model, c.width, c.height, *c.params] for c in model.cameras]
    points = [[p.point_id, *p.xyz, *p.rgb, p.error, *chain(*p.track)] for p in model.points]
    return cameras, images, points


def write_colmap_binary(model: ColmapModel, directory: Path) -> None:
    cameras, images, points = _flat_rows(model)
    data = [struct.pack("<Q", len(rows)) for rows in (cameras, model.images, points)]
    data[0] += b"".join(
        struct.pack(f"<IiQQ{len(row) - 4}d", row[0], _MODEL_NAMES.index(row[1]), *row[2:])
        for row in cameras
    )
    data[1] += b"".join(
        struct.pack("<I7dI", *head)
        + name.encode()
        + struct.pack("<xQ" + len(row) // 3 * "ddq", len(row) // 3, *row)
        for (*head, name), row in zip(images[::2], images[1::2], strict=True)
    )
    data[2] += b"".join(
        struct.pack(f"<Q3d3BdQ{len(row) - 8}I", *row[:8], len(row) // 2 - 4, *row[8:])
        for row in points
    )
    for path, content in zip(_paths(directory, "bin"), data, strict=True):
        path.write_bytes(content)


def _texts(model: ColmapModel) -> list[str]:
    parts = ([" ".join(map(str, row)) for row in rows] for rows in _flat_rows(model))
    return ["\n".join([f"# {stem}", *part, ""]) for stem, part in zip(_STEMS, parts, strict=True)]


def write_colmap_text(model: ColmapModel, directory: Path) -> None:
    for path, text in zip(_paths(directory, "txt"), _texts(model), strict=True):
        path.write_text(text, encoding="utf-8")


def read_colmap_model(directory: Path, fmt: ColmapFormat = ColmapFormat.AUTO) -> ColmapModel:
    if ColmapFormat(fmt) is ColmapFormat.AUTO:
        binary = all(map(Path.is_file, _paths(directory, "bin")))
        fmt = ColmapFormat.BINARY if binary else ColmapFormat.TEXT
    return (read_colmap_binary if fmt == ColmapFormat.BINARY else read_colmap_text)(directory)


def colmap_to_bundle(model: ColmapModel) -> BundleProblem:
    """One camera per image; images and points are ordered by ascending id."""
    return parse_colmap_text(*_texts(model))  # with exact literals


def _ranks(ids: Iterable[int]) -> Array:
    return np.unique([*ids], return_inverse=True)[1]


def _centre(camera: ColmapCamera) -> list[float]:
    return [camera.params[position] for position in _MODEL_LAYOUT[camera.model][1][2:4]]


def bundle_to_colmap(model: ColmapModel, refined_problem: BundleProblem) -> ColmapModel:
    """Put a refined state of ``colmap_to_bundle(model)`` into the model.

    Every image gets its own RADIAL camera. The first image of a shared camera keeps its id.
    """
    source, refined = colmap_to_bundle(model), refined_problem
    reset = refined.with_state(source.cameras, source.points)
    same = problem_sha256(reset) == problem_sha256(source)
    require(same, "the problem is not from this model")
    cameras = {item.camera_id: item for item in model.cameras}
    images, used, unused_id = [], set(), max(cameras) + 1
    states = refined.cameras[_ranks(item.image_id for item in model.images)]
    quaternions = quaternion_from_angle_axis(states[:, :3]).tolist()
    for image, (w, x, y, z), row in zip(model.images, quaternions, states.tolist(), strict=True):
        tx, ty, tz, focal, k1, k2 = row[3:]
        old, camera_id = cameras[image.camera_id], image.camera_id
        if camera_id in used:
            camera_id, unused_id = unused_id, unused_id + 1
        used.add(camera_id)
        lens = "RADIAL", old.width, old.height, (focal, *_centre(old), k1, k2)
        cameras[camera_id] = ColmapCamera(camera_id, *lens)
        pose = (x, -w, z, -y), (tx, -ty, -tz), camera_id
        images.append(ColmapImage(image.image_id, *pose, image.name, image.keypoints))

    states = refined.points[_ranks(item.point_id for item in model.points)].tolist()
    points = [
        replace(item, xyz=tuple(xyz), error=-1.0)  # not computed, as COLMAP marks it
        for item, xyz in zip(model.points, states, strict=True)
    ]
    return ColmapModel(tuple(cameras.values()), tuple(images), tuple(points))


def _numbers(value: object, shape: tuple[int, ...], label: str) -> Array:
    array = np.array(value)
    numeric = array.dtype.kind in "iuf" and array.shape == shape and np.isfinite(array).all()
    require(numeric, f"{label}: expected finite numbers of shape {shape}")
    return array.astype(np.float64)


def _rigid(value: object, rows: int, label: str) -> Array:
    matrix = _numbers(value, (rows, 4), label)
    rotation = matrix[:3, :3]
    orthogonal = np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-5)  # or FP32
    rigid = orthogonal and np.linalg.det(rotation) > 0.0 and (matrix[3:] == np.eye(4)[3]).all()
    require(rigid, f"{label}: not a rigid transform")
    return matrix[:3]


def _frame_intrinsics(document: dict, frame: dict) -> list[float]:
    lens = frame | document  # global values win, as in Nerfstudio
    model = lens.get("camera_model", "OPENCV")
    require(model in ("OPENCV", *_MODEL_NAMES), f"unsupported camera model {model}")
    for key in _ZERO_TERMS:
        require(document.get(key, 0) == frame.get(key, 0) == 0, f"unsupported non-zero {key}")
    values = [lens.get(key) for key in ("fl_x", "fl_y", "cx", "cy")]
    values += [lens.get(key, 0.0) for key in ("k1", "k2")]
    fl_x, fl_y, *rest = _numbers(values, (6,), "frame intrinsics").tolist()
    require(fl_x == fl_y and fl_x > 0.0, "fl_x and fl_y must be equal and positive")
    return [fl_x, *rest]


@dataclass(frozen=True)
class NerfstudioTransforms:
    """A validated transforms.json; ``document`` also keeps the keys that are unused here."""

    document: dict[str, object]

    def __post_init__(self) -> None:
        self.arrays()

    def arrays(self) -> tuple[Array, Array, Array]:
        """Camera-to-world (F, 3, 4), rows (f, cx, cy, k1, k2) and applied_transform (3, 4)."""
        document = self.document
        frames = document.get("frames") if isinstance(document, dict) else None
        listed = isinstance(frames, list) and {*map(type, frames)} == {dict}
        require(listed, "transforms: expected an object with a list of frames")
        require(document.get("applied_scale", 1.0) == 1.0, "applied_scale is unsupported")
        poses = [_rigid(item.get("transform_matrix"), 4, "transform_matrix") for item in frames]
        intrinsics = [_frame_intrinsics(document, item) for item in frames]
        applied = document.get("applied_transform", np.eye(3, 4))
        return np.array(poses), np.array(intrinsics), _rigid(applied, 3, "applied_transform")


def _read_json(path: Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_nerfstudio_transforms(path: Path) -> NerfstudioTransforms:
    return NerfstudioTransforms(_read_json(path))


def write_nerfstudio_transforms(transforms: NerfstudioTransforms, path: Path) -> None:
    text = json.dumps(transforms.document, indent=2, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")


def _angle_axis_from_matrix(matrices: Array) -> Array:
    """The leading eigenvector is the quaternion of the nearest rotation."""
    trace = np.trace(matrices, axis1=1, axis2=2)[:, None, None]
    form = np.empty((len(matrices), 4, 4))
    form[:, :1, :1] = trace
    skew = (matrices.swapaxes(1, 2) - matrices)[:, [1, 2, 0], [2, 0, 1]]
    form[:, 0, 1:] = form[:, 1:, 0] = skew
    form[:, 1:, 1:] = matrices + matrices.swapaxes(1, 2) - trace * np.eye(3)
    return angle_axis_from_quaternion(np.linalg.eigh(form)[1][:, :, -1])


def nerfstudio_to_bundle(
    transforms: NerfstudioTransforms,
    points: Array,
    observations: Array,
    camera_index: Array,
    point_index: Array,
) -> BundleProblem:
    """One camera per frame. ``observations`` are pixels (u, v) from the top left corner.

    A stored pose is ``applied_transform * c2w``, but ``points`` are in the original world.
    """
    stored, intrinsics, applied = transforms.arrays()
    inverse = stored[:, :, :3].swapaxes(1, 2)
    rotation = _angle_axis_from_matrix(inverse @ applied[:, :3])
    translation = inverse @ (applied[:, 3:] - stored[:, :, 3:])
    cameras = np.hstack([rotation, translation[:, :, 0], intrinsics[:, [0, 3, 4]]])
    raw = BundleProblem(cameras, points, camera_index, point_index, observations)
    centred = (raw.observations - intrinsics[raw.camera_index, 1:3]) * [1.0, -1.0]
    return replace(raw, observations=centred)


def update_nerfstudio_transforms(
    transforms: NerfstudioTransforms, refined_problem: BundleProblem
) -> NerfstudioTransforms:
    """Put refined poses, focal lengths, k1 and k2 into the frames, in the stored world.

    Global intrinsics would win, so they are removed, as are zero terms and camera angles.
    """
    cameras, (stored, _, applied) = refined_problem.cameras, transforms.arrays()
    require(len(cameras) == len(stored), f"{len(cameras)} cameras for {len(stored)} frames")
    inverse = np.stack([_rotate(cameras, axis) for axis in np.eye(3)], axis=1)
    turn = applied[:, :3] @ inverse
    poses = np.concatenate([turn, applied[:, 3:] - turn @ cameras[:, 3:6, None]], axis=2)
    document = copy.deepcopy(transforms.document)
    for source in (document, *document["frames"]):
        for key in ("camera_angle_x", "camera_angle_y", *_ZERO_TERMS, *_REFINED):
            source.pop(key, None)
    for frame, pose, row in zip(document["frames"], poses.tolist(), cameras.tolist(), strict=True):
        frame["transform_matrix"] = [*pose, [0.0, 0.0, 0.0, 1.0]]
        frame |= zip(_REFINED, (row[6], *row[6:]), strict=True)
    return NerfstudioTransforms(document)


def read_tracks_json(path: Path) -> Tracks:
    """An object with four arrays, which ``nerfstudio_to_bundle`` checks."""
    document = _read_json(path)
    require(isinstance(document, dict), "tracks: expected an object")
    names = "points", "observations", "camera_index", "point_index"
    return tuple(np.array(document.get(name)) for name in names)


def tracks_from_colmap(transforms: NerfstudioTransforms, model: ColmapModel) -> Tracks:
    """Each frame needs exactly one image whose name is the end of its ``file_path``."""
    points = colmap_to_bundle(model).points  # by ascending id
    order = {key: i for i, key in enumerate(sorted(item.point_id for item in model.points))}
    widths, rows = {item.camera_id: item.width for item in model.cameras}, []
    for position, frame in enumerate(transforms.document["frames"]):
        path = f"/{frame.get('file_path')}"
        found = [item for item in model.images if path.endswith(f"/{item.name}")]
        require(len(found) == 1, f"frame {path} matches {len(found)} COLMAP images")
        width = widths[found[0].camera_id]
        same = (frame | transforms.document).get("w", width) == width
        require(same, f"frame {path} has another width than the COLMAP image")
        matched = (row for row in found[0].keypoints if row[2] != UNMATCHED)
        rows += [(u, v, position, order[key]) for u, v, key in matched]
    require(rows, "the frames have no tracks")
    pixels, indices = np.array([row[:2] for row in rows]), np.array([row[2:] for row in rows])
    return points, pixels, *indices.T
