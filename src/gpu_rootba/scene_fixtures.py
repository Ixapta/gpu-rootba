"""Deterministic scenes, labelled synthetic: not BAL, 1DSfM or COLMAP measurements.

The projection here rotates with quaternions and is separate from the oracle, so a shared
formula error cannot hide.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gpu_rootba.problem_io import (
    Array,
    BundleProblem,
    ProblemOrigin,
    angle_axis_from_quaternion,
    multiply_quaternions,
    quaternion_from_angle_axis,
    require,
)


@dataclass(frozen=True)
class SceneSpec:
    camera_count: int = 6
    point_count: int = 40
    track_length: int = 4
    parallax: float = 0.6  # radians between the first and last camera of a track
    pixel_noise: float = 0.5
    outlier_fraction: float = 0.0
    initial_perturbation: float = 0.02  # radians, scene units, relative focal error
    seed: int = 0

    def __post_init__(self) -> None:
        cameras, points, track = self.camera_count, self.point_count, self.track_length
        require(2 <= track <= cameras < points + track, "invalid track length")
        require(2 * points * track > 9 * cameras + 3 * points, "too few residuals")
        geometry = 0.0 < self.parallax <= np.pi and 0.0 <= self.initial_perturbation <= 0.2
        noise = 0.0 < self.pixel_noise < np.inf and 0.0 <= self.outlier_fraction < 1.0
        require(geometry and noise, "scene parameter out of range")


def _rotate(quaternion: Array, vector: Array) -> Array:
    axis = quaternion[:, 1:]
    return vector + 2.0 * np.cross(axis, np.cross(axis, vector) + quaternion[:, :1] * vector)


def _slopes(rotation: Array, translation: Array, points: Array) -> Array:
    local = _rotate(rotation, points) + translation
    require((local[:, 2] < 0.0).all(), "a point lies behind a camera")
    return local[:, :2] / -local[:, 2:]


def build_synthetic_scene(spec: SceneSpec) -> BundleProblem:
    """Build the scene of ``spec``; equal specs give bit-identical problems."""
    rng = np.random.default_rng(spec.seed)
    cameras, track = spec.camera_count, spec.track_length

    # Cameras orbit the y axis at radius 5 and look along their own -z axis to the scene.
    yaw = spec.parallax * (np.arange(cameras) - 0.5 * (cameras - 1)) / (track - 1)
    height = 0.25 * spec.parallax * rng.uniform(-1.0, 1.0, cameras)
    centre = 5.0 * np.stack([np.sin(yaw), height, np.cos(yaw)], axis=1)
    tilt = quaternion_from_angle_axis(rng.uniform(-0.05, 0.05, (cameras, 3)))
    turn = quaternion_from_angle_axis(np.outer(yaw, [0.0, -1.0, 0.0]))
    rotation = multiply_quaternions(tilt, turn)
    translation = -_rotate(rotation, centre)
    focal = rng.uniform(500.0, 900.0, cameras)
    k1, k2 = rng.uniform(-0.12, -0.04, cameras), rng.uniform(0.01, 0.05, cameras)
    points = rng.uniform(-1.0, 1.0, (spec.point_count, 3))
    first = np.arange(spec.point_count) % (cameras - track + 1)
    view = (first[:, None] + np.arange(track)).ravel()
    point_index = np.repeat(np.arange(spec.point_count), track)

    slope = _slopes(rotation[view], translation[view], points[point_index])
    squared = np.sum(slope**2, axis=1)
    gain = focal[view] * (1.0 + squared * (k1[view] + squared * k2[view]))
    observations = gain[:, None] * slope + rng.normal(0.0, spec.pixel_noise, slope.shape)
    outliers = rng.permutation(view.size)[: round(spec.outlier_fraction * view.size)]
    bearing = rng.uniform(0.0, 2.0 * np.pi, outliers.size)
    offset = np.stack([np.cos(bearing), np.sin(bearing)], axis=1)
    observations[outliers] += rng.uniform(20.0, 60.0, (outliers.size, 1)) * offset

    def jitter(*shape: int) -> Array:
        return spec.initial_perturbation * rng.uniform(-1.0, 1.0, shape)

    delta = quaternion_from_angle_axis(jitter(cameras, 3))
    rotation = multiply_quaternions(delta, rotation)
    translation = _rotate(delta, translation) + jitter(cameras, 3)
    focal = focal * (1.0 + jitter(cameras))
    points = points + jitter(*points.shape)
    _slopes(rotation[view], translation[view], points[point_index])  # checks the depth
    pose = angle_axis_from_quaternion(rotation), translation
    state = np.column_stack([*pose, focal, k1, k2]), points
    return BundleProblem(*state, view, point_index, observations, ProblemOrigin.SYNTHETIC)


def write_colmap_text(problem: BundleProblem) -> tuple[str, str, str]:
    """Contents of cameras.txt, images.txt and points3D.txt, one RADIAL camera per image."""
    label = f"# origin: {problem.origin.value}; generated text, not a COLMAP measurement"
    cx, cy = 640.5, 360.25
    cameras, images, points = [label], [label], [label]
    tracks = [[] for _ in range(problem.point_count)]
    quaternions = quaternion_from_angle_axis(problem.cameras[:, :3]).tolist()
    for index, camera in enumerate(problem.cameras.tolist(), start=1):
        (w, x, y, z), (tx, ty, tz, focal, k1, k2) = quaternions[index - 1], camera[3:]
        cameras.append(f"{index} RADIAL 1281 721 {focal!r} {cx!r} {cy!r} {k1!r} {k2!r}")
        pose = " ".join(map(repr, (x, -w, z, -y, tx, -ty, -tz)))
        images.append(f"{index} {pose} {index} synthetic view {index}.png")
        keypoints = ["1.5 2.5 -1"]  # unmatched, as in real exports
        for row in np.flatnonzero(problem.camera_index == index - 1).tolist():
            point = int(problem.point_index[row])
            u, v = problem.observations[row].tolist()
            tracks[point].append(f"{index} {len(keypoints)}")
            keypoints.append(f"{u + cx!r} {cy - v!r} {point + 1}")
        images.append(" ".join(keypoints))
    for index, (x, y, z) in enumerate(problem.points.tolist()):
        track = " ".join(tracks[index])
        points.append(f"{index + 1} {x!r} {y!r} {z!r} 128 128 128 -1 {track}")
    return "\n".join(cameras) + "\n", "\n".join(images) + "\n", "\n".join(points) + "\n"
