"""FP64 bundle adjustment problems and strict BAL / COLMAP text parsers.

Camera convention (University of Washington BAL): ``P = R*X + t``, ``p = -P.xy / P.z``,
``pixel = f * (1 + k1*|p|^2 + k2*|p|^4) * p`` with camera rows
``[angle_axis(3), translation(3), f, k1, k2]``. Malformed input raises ``ValueError``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np

Array = np.ndarray


class ProblemOrigin(StrEnum):
    PARSED_TEXT = "parsed_text"  # says nothing about which dataset the text came from
    SYNTHETIC = "synthetic"


# Parameter count and positions of (fx, fy, cx, cy, k1, k2) per COLMAP model. A zero is
# appended to the parameters, so position -1 denotes an absent radial term.
_MODEL_LAYOUT = {
    "SIMPLE_PINHOLE": (3, (0, 0, 1, 2, -1, -1)),
    "PINHOLE": (4, (0, 1, 2, 3, -1, -1)),
    "SIMPLE_RADIAL": (4, (0, 0, 1, 2, 3, -1)),
    "RADIAL": (5, (0, 0, 1, 2, 3, 4)),
}


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True, eq=False)
class BundleProblem:
    """A validated problem with read-only FP64 parameters and int64 indices."""

    cameras: Array  # (C, 9)
    points: Array  # (P, 3)
    camera_index: Array  # (N,)
    point_index: Array  # (N,)
    observations: Array  # (N, 2)
    origin: ProblemOrigin = ProblemOrigin.PARSED_TEXT

    def __post_init__(self) -> None:
        count = np.size(self.camera_index)
        require(count > 0, "a problem needs at least one observation")
        for name, shape, dtype in (
            ("cameras", (len(self.cameras), 9), np.float64),
            ("points", (len(self.points), 3), np.float64),
            ("observations", (count, 2), np.float64),
            ("camera_index", (count,), np.int64),
            ("point_index", (count,), np.int64),
        ):
            source = np.asarray(getattr(self, name))
            require(source.shape == shape, f"{name} must have shape {shape}")
            require(np.can_cast(source.dtype, dtype), f"{name} has an unsuitable type")
            array = np.array(source, dtype=dtype, order="C")
            require(np.isfinite(array).all(), f"non-finite value in {name}")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        require((self.cameras[:, 6] > 0.0).all(), "focal lengths must be positive")
        pairs = np.stack([self.camera_index, self.point_index])
        bounds = [self.camera_count], [self.point_count]
        require(((pairs >= 0) & (pairs < bounds)).all(), "index out of range")
        require(np.unique(pairs, axis=1).shape[1] == count, "duplicate observation")

    @property
    def camera_count(self) -> int:
        return len(self.cameras)

    @property
    def point_count(self) -> int:
        return len(self.points)

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    def with_state(self, cameras: Array, points: Array) -> BundleProblem:
        same = np.shape(cameras) == self.cameras.shape and np.shape(points) == self.points.shape
        require(same, "state shape does not match the problem")
        return replace(self, cameras=cameras, points=points)


def problem_sha256(problem: BundleProblem) -> str:
    """Digest of all numeric content: counts, indices, observations and the initial state."""
    p = problem
    digest = hashlib.sha256()
    counts = np.array([p.camera_count, p.point_count, p.observation_count])
    for integers in (counts, p.camera_index, p.point_index):
        digest.update(integers.astype("<i8").tobytes())
    for reals in (p.observations, p.cameras, p.points):
        digest.update(reals.astype("<f8").tobytes())
    return digest.hexdigest()


def quaternion_from_angle_axis(angle_axis: Array) -> Array:
    half = 0.5 * np.linalg.norm(angle_axis, axis=-1, keepdims=True)
    return np.concatenate([np.cos(half), 0.5 * np.sinc(half / np.pi) * angle_axis], axis=-1)


def angle_axis_from_quaternion(quaternion: Array) -> Array:
    """Convert (w, x, y, z) rows to angle-axis; accurate at angles 0 and pi."""
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    require(np.isfinite(norm).all() and (norm > 0.0).all(), "degenerate quaternion")
    q = quaternion / norm * np.where(quaternion[..., :1] < 0.0, -1.0, 1.0)
    sine = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    safe = np.where(sine > 0.0, sine, 1.0)
    return q[..., 1:] * np.where(sine > 0.0, 2.0 * np.arctan2(sine, q[..., :1]) / safe, 2.0)


def multiply_quaternions(left: Array, right: Array) -> Array:
    """Row-wise product; the result applies ``right`` first."""
    a, u, b, v = left[:, :1], left[:, 1:], right[:, :1], right[:, 1:]
    scalar = a * b - np.sum(u * v, axis=1, keepdims=True)
    return np.concatenate([scalar, a * v + b * u + np.cross(u, v)], axis=1)


def _integer(token: str) -> int:
    return int(token.replace("_", "x"))  # Python itself accepts digit separators


def _reals(tokens: Iterable[str]) -> list[float]:
    values = [float(token.replace("_", "x")) for token in tokens]
    require(np.isfinite(values).all(), "non-finite value in text")
    return values


def parse_bal_text(text: str) -> BundleProblem:
    """Parse BAL text: a header line, N observation lines, then 9*C + 3*P parameters."""
    rows = [fields for fields in map(str.split, text.splitlines()) if fields]
    require(rows and len(rows[0]) == 3, "the BAL header needs exactly three counts")
    cameras, points, count = map(_integer, rows[0])
    require(min(cameras, points, count) > 0, "BAL counts must be positive")
    observed = rows[1 : count + 1]
    complete = len(observed) == count and all(len(row) == 4 for row in observed)
    require(complete, "missing or malformed observation line")
    state = np.array(_reals(token for row in rows[count + 1 :] for token in row))
    split = 9 * cameras
    require(state.size == split + 3 * points, "missing parameters or trailing data")
    return BundleProblem(
        state[:split].reshape(-1, 9),
        state[split:].reshape(-1, 3),
        np.array([_integer(row[0]) for row in observed]),
        np.array([_integer(row[1]) for row in observed]),
        np.array([_reals(row[2:]) for row in observed]),
    )


def write_bal_text(problem: BundleProblem) -> str:
    """Write BAL text using shortest round-trip FP64 literals."""
    p = problem
    lines = [f"{p.camera_count} {p.point_count} {p.observation_count}"]
    for camera, point, (x, y) in zip(
        p.camera_index, p.point_index, p.observations.tolist(), strict=True
    ):
        lines.append(f"{camera} {point} {x!r} {y!r}")
    lines += map(repr, [*p.cameras.ravel().tolist(), *p.points.ravel().tolist()])
    return "\n".join(lines) + "\n"


def _data_rows(text: str) -> list[list[str]]:
    rows = [line.split() for line in text.splitlines()]
    return [row for row in rows if row and not row[0].startswith("#")]


def _colmap_intrinsics(text: str) -> dict[int, tuple[float, ...]]:
    intrinsics = {}
    for row in _data_rows(text):
        require(len(row) > 4 and row[1] in _MODEL_LAYOUT, "unsupported COLMAP camera")
        size, positions = _MODEL_LAYOUT[row[1]]
        require(len(row) == 4 + size, "wrong camera parameter count")
        parameters = [*_reals(row[4:]), 0.0]
        fx, fy, cx, cy, k1, k2 = (parameters[position] for position in positions)
        require(fx == fy and fx > 0.0, "focal lengths must be equal and positive")
        camera_id = _integer(row[0])
        require(camera_id not in intrinsics, "duplicate camera id")
        intrinsics[camera_id] = (fx, cx, cy, k1, k2)
    return intrinsics


def _colmap_points(text: str) -> tuple[dict[int, list[float]], dict[tuple[int, int], int]]:
    points, tracks = {}, {}
    for row in _data_rows(text):
        require(len(row) >= 8 and len(row) % 2 == 0, "malformed COLMAP point line")
        point_id = _integer(row[0])
        require(point_id >= 0 and point_id not in points, "invalid or duplicate point id")
        points[point_id] = _reals(row[1:8])[:3]
        for element in zip(map(_integer, row[8::2]), map(_integer, row[9::2]), strict=True):
            require(element not in tracks, "keypoint listed twice in the point tracks")
            tracks[element] = point_id
    return points, tracks


def parse_colmap_text(cameras_text: str, images_text: str, points_text: str) -> BundleProblem:
    """Parse cameras.txt, images.txt and points3D.txt into the BAL convention.

    With ``S = diag(1, -1, -1)`` the pose becomes ``S*[R|t]`` and a keypoint ``(u, v)``
    becomes ``(u - cx, cy - v)``. Images and points are ordered by ascending id.
    """
    intrinsics = _colmap_intrinsics(cameras_text)
    points, tracks = _colmap_points(points_text)
    images, links = {}, {}
    lines = iter(images_text.splitlines())
    for line in lines:
        head = line.split(None, 9)
        if not head or head[0].startswith("#"):
            continue
        # The keypoint line follows directly and may be empty, but not missing.
        fields = next(lines, "missing").split()
        require(len(head) == 10 and len(fields) % 3 == 0, "malformed COLMAP image entry")
        image_id, camera_id = _integer(head[0]), _integer(head[8])
        require(image_id not in images, "duplicate image id")
        require(camera_id in intrinsics, "image refers to an unknown camera")
        qw, qx, qy, qz, tx, ty, tz = _reals(head[1:8])
        focal, cx, cy, k1, k2 = intrinsics[camera_id]
        # Quaternion product of S, a half turn about x, with the COLMAP rotation.
        rotation = angle_axis_from_quaternion(np.array([-qx, qw, -qz, qy]))
        matched = []
        for slot in range(len(fields) // 3):
            u, v = _reals(fields[3 * slot : 3 * slot + 2])
            point_id = _integer(fields[3 * slot + 2])
            if point_id != -1:
                require(point_id in points, "keypoint refers to an unknown point")
                links[image_id, slot] = point_id
                matched.append((point_id, u - cx, cy - v))
        images[image_id] = ([*rotation, tx, -ty, -tz, focal, k1, k2], matched)
    require(links == tracks, "point tracks disagree with the image keypoints")

    order = {point_id: position for position, point_id in enumerate(sorted(points))}
    ordered = [images[image_id] for image_id in sorted(images)]
    rows = [(view, *row) for view, (_, matched) in enumerate(ordered) for row in matched]
    return BundleProblem(
        np.array([camera for camera, _ in ordered]),
        np.array([points[point_id] for point_id in order]),
        np.array([row[0] for row in rows]),
        np.array([order[row[1]] for row in rows]),
        np.array([row[2:] for row in rows]),
    )
