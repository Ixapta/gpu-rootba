import json
import math
import sys
from dataclasses import asdict, replace
from fractions import Fraction

import numpy as np
import pytest

import gpu_rootba.oracle as oracle
import gpu_rootba.problem_io as text_io
import gpu_rootba.reference_fp32 as fp32
import gpu_rootba.scene_fixtures as scenes
import gpu_rootba.sota_contract as sota

F32, F64 = np.float32, np.float64
L2, HUBER = oracle.LossKind
SPECS = (
    scenes.SceneSpec(seed=1),
    scenes.SceneSpec(camera_count=8, point_count=60, track_length=5, parallax=0.3, seed=2),
    scenes.SceneSpec(camera_count=7, point_count=50, outlier_fraction=0.05, seed=3),
)
SCENES = tuple(map(scenes.build_synthetic_scene, SPECS))
HAND_BAL = "1 2 2\n0 0 54.03125 4\n0 1 0 0\n0 0 0\n0 0 0\n100 0.5 0.25\n1 0 -2\n0 1 -1\n"


def _objective(problem, loss=L2, delta=1.0):
    return oracle.evaluate_objective(problem, loss, delta).objective


def _relative(value, expected):
    return float(np.linalg.norm(value - expected) / np.linalg.norm(expected))


def _rejects(function, *arguments, **named):
    with pytest.raises(ValueError):
        function(*arguments, **named)


def _stored(path, text):
    path.write_text(text)
    return path.read_text()


def test_scenes_and_text_round_trips(tmp_path):
    for spec, scene in zip(SPECS, SCENES, strict=True):
        digest = text_io.problem_sha256(scene)
        assert text_io.problem_sha256(scenes.build_synthetic_scene(spec)) == digest
        assert scene.origin is text_io.ProblemOrigin.SYNTHETIC
        assert (oracle._project(scene)[1][:, 2] < 0.0).all()
        assert np.abs(scene.cameras[:, 7:]).min() > 0.0
        # The generator projects with separate code: at the true state only noise remains.
        exact = replace(spec, initial_perturbation=0.0, outlier_fraction=0.0)
        noise = oracle.evaluate_objective(scenes.build_synthetic_scene(exact)).residuals
        assert np.std(noise) == pytest.approx(spec.pixel_noise, rel=0.2)

        parsed = text_io.parse_bal_text(_stored(tmp_path / digest, text_io.write_bal_text(scene)))
        assert parsed.cameras.tobytes() == scene.cameras.tobytes()
        assert text_io.problem_sha256(parsed) == digest  # covers all other arrays
        parts = scenes.write_colmap_text(scene)
        text = [_stored(tmp_path / f"{digest}.{i}", part) for i, part in enumerate(parts)]
        assert all("synthetic" in part.splitlines()[0] for part in text)
        for loss in (L2, HUBER):
            objective = _objective(text_io.parse_colmap_text(*text), loss)
            assert objective == pytest.approx(_objective(parsed, loss), rel=1e-10)


def _colmap(camera, u=1.0, v=1.0):
    images = f"4 1 0 0 0 0 0 0 7 a b.png\n9 9 -1 {u} {v} 5\n9 1 0 0 0 0 0 0 7 c.png\n\n"
    return text_io.parse_colmap_text(f"7 {camera}", images, "5 0.5 0.25 2 0 0 0 -1 4 1\n")


def test_colmap_models_axes_and_shared_intrinsics():
    # COLMAP: x/z = 0.25, y/z = 0.125, |p|^2 = 0.078125, focal 100, centre (10, 20).
    s = 0.078125
    for camera, radial in (
        ("SIMPLE_PINHOLE 64 48 100 10 20", 1.0),
        ("PINHOLE 64 48 100 100 10 20", 1.0),
        ("SIMPLE_RADIAL 64 48 100 10 20 0.5", 1 + 0.5 * s),
        ("RADIAL 64 48 100 10 20 0.5 0.25", 1 + 0.5 * s + 0.25 * s * s),
    ):
        problem = _colmap(camera, 10 + 25 * radial, 20 + 12.5 * radial)
        assert problem.camera_count == 2 and problem.observation_count == 1
        assert (problem.cameras[0] == problem.cameras[1]).all()
        assert problem.observations[0] == pytest.approx([25 * radial, -12.5 * radial])
        assert np.abs(oracle.evaluate_objective(problem).residuals).max() < 1e-12


def test_malformed_text_is_rejected():
    edits = [("1 2 2", counts) for counts in ("1 2 3", "1 2 1", "1 3 2", "1 0 2", "1 2")]
    rows = ("0 2 0 0", "-1 1 0 0", "0 0 0 0", "0 1.0 0 0", "0 1 0", "0 1 nan 0")
    edits += [("0 1 0 0", row) for row in rows]
    edits += [("0.25", "inf"), ("0.25", "x"), ("100", "0"), ("100", "-100")]
    edits += [("0 1 -1\n", "0 1\n"), ("0 1 -1\n", "0 1 -1\n7\n")]
    for old, new in edits:
        _rejects(text_io.parse_bal_text, HAND_BAL.replace(old, new, 1))
    for camera in (
        "OPENCV 64 48 100 100 10 20 0 0 0 0",
        "PINHOLE 64 48 100 101 10 20",
        "PINHOLE 64 48 -100 -100 10 20",
        "PINHOLE 64 48 100 100 10 20 0",
        "PINHOLE 64 48 100 100 nan 20",
    ):
        _rejects(_colmap, camera)
    cameras, images, points = scenes.write_colmap_text(SCENES[0])
    for parts in (
        (images.replace("1.5 2.5 -1", "1.5 2.5 -1 3.0", 1), points),
        (images.replace("1.5 2.5 -1", "1.5 2.5 9999", 1), points),
        (images[: images.rindex("\n6 ")], points),
        (images, points[: points.rindex("\n40 ")]),
        (images, points + "1 0 0 0 0 0 0 0\n"),
    ):
        _rejects(text_io.parse_colmap_text, cameras, *parts)


def test_objective_matches_hand_computed_values():
    # Point 0: p = (0.5, 0), radial = 1 + 0.5/4 + 0.25/16 = 1.140625, pixel (57.03125, 0).
    # Point 1: p = (0, 1), radial = 1.75, pixel (0, 175).
    problem = text_io.parse_bal_text(HAND_BAL)
    residuals = oracle.evaluate_objective(problem).residuals
    assert residuals == pytest.approx(np.array([[3.0, -4.0], [0.0, 175.0]]), rel=1e-12)
    assert _objective(problem) == pytest.approx(0.5 * (25.0 + 30625.0), rel=1e-12)
    near = replace(problem, observations=np.array([[54.03125, 4.0], [0.0, 174.5]]))
    robust = oracle.evaluate_objective(near, HUBER, 2.0)
    assert robust.losses == pytest.approx([2 * 2 * 5.0 - 4.0, 0.25], rel=1e-12)
    assert robust.objective == pytest.approx(0.5 * 16.25, rel=1e-12)
    flat = problem.with_state(problem.cameras, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -1.0]]))
    assert _objective(flat) == math.inf
    _rejects(oracle.evaluate_jacobians, flat)


def _central_pairs(scene):
    """States displaced along every tangent direction, with the full step width."""
    sizes = np.tile([1e-5] * 6 + [1e-2, 1e-4, 1e-4], scene.camera_count)
    for row in np.diag(np.append(sizes, np.full(scene.points.size, 1e-5))):
        camera, point = row[: sizes.size].reshape(-1, 9), row[sizes.size :].reshape(-1, 3)
        plus = oracle.retract_state(scene, camera, point)
        yield plus, oracle.retract_state(scene, -camera, -point), 2.0 * row.max()


def test_derivatives_match_central_differences():
    for scene in SCENES:
        pairs = list(_central_pairs(scene))
        analytic, _ = oracle.dense_weighted_system(scene)
        for column, (plus, minus, width) in enumerate(pairs):
            upper, lower = (oracle.evaluate_objective(end).residuals for end in (plus, minus))
            assert _relative((upper - lower).ravel() / width, analytic[:, column]) <= 1e-6
        for loss in (L2, HUBER):
            report = oracle.evaluate_normal_gradient(scene, loss, 3.0)
            gradient = np.append(report.camera, report.point)
            numeric = [
                (_objective(plus, loss, 3.0) - _objective(minus, loss, 3.0)) / width
                for plus, minus, width in pairs
            ]
            assert _relative(numeric, gradient) <= 1e-5
            assert report.inf_norm == np.abs(gradient).max()


def test_reference_solver_is_stationary():
    for scene in SCENES:
        for loss in (L2, HUBER):
            result = oracle.solve_reference_fp64(scene, loss)
            assert result.solver_label == "ixapta_internal_fp64_dense_lm" and result.converged
            start = oracle.evaluate_normal_gradient(scene, loss).inf_norm
            assert result.gradient_inf_norm <= 1e-6 * start
            assert 1.0 < result.objective < _objective(scene, loss)


def _landmark(scene, point):
    """FP32 blocks (Jl, Jc, r) of one landmark with normalized camera columns."""
    jacobian, residual = oracle.dense_weighted_system(scene)
    rows = np.repeat(scene.point_index == point, 2)
    camera, points = np.split(jacobian[rows], [scene.cameras.size], axis=1)
    camera = camera / np.maximum(np.linalg.norm(camera, axis=0), 1e-30)
    landmark = points[:, 3 * point : 3 * point + 3]
    return landmark.astype(F32), camera.astype(F32), residual[rows].astype(F32)


def _schur(landmark, camera, residual, damping, kind):
    """Explicit Schur complement in precision ``kind``; the last column is the gradient."""
    jl, jc = landmark.astype(kind), camera.astype(kind)
    right = np.column_stack([jc, residual.astype(kind)])
    normal = jl.T @ jl + kind(damping) * np.eye(3, dtype=kind)
    return jc.T @ right - (jc.T @ jl) @ np.linalg.solve(normal, jl.T @ right)


def test_landmark_qr_matches_the_fp64_schur_complement():
    for scene in SCENES:
        for point in range(0, scene.point_count, 7):
            block = _landmark(scene, point)
            for damping in (0.0, 1.0, 1e4):
                result = fp32.marginalize_landmark_qr(*block, damping)
                assert result.camera_block.dtype == result.residual.dtype == F32
                exact = _schur(*block, damping, F64)
                reduced = result.camera_block.astype(F64)
                assert _relative(reduced.T @ reduced, exact[:, :-1]) <= 1e-4
                error = np.linalg.norm(reduced.T @ result.residual - exact[:, -1])
                assert error <= 1e-4 * np.linalg.norm(block[2])
    _rejects(fp32.marginalize_landmark_qr, *(part[:2] for part in block))
    _rejects(fp32.marginalize_landmark_qr, block[0].astype(F64), *block[1:])


def test_landmark_qr_beats_explicit_schur_at_low_parallax():
    # A perturbed start would add baseline.
    for seed in range(4):
        spec = replace(SPECS[0], parallax=1e-3, initial_perturbation=0.0, seed=seed)
        scene = scenes.build_synthetic_scene(spec)
        gains = []
        for point in range(spec.point_count):
            block = _landmark(scene, point)
            assert np.linalg.cond(block[0].astype(F64)) >= 1e3
            exact, explicit = (_schur(*block, 0.0, kind)[:, :-1] for kind in (F64, F32))
            assert explicit.dtype == F32
            reduced = fp32.marginalize_landmark_qr(*block).camera_block.astype(F64)
            error = _relative(reduced.T @ reduced, exact)
            assert error <= 1e-4
            gains.append(_relative(explicit, exact) / error)
        # A single explicit complement can be accurate by chance.
        assert gains[0] >= 10.0 and np.median(gains) >= 100.0


def test_only_compensated_dot_meets_the_dot2_bound():
    unit = Fraction(1, 2**24)
    rng = np.random.default_rng(5)
    for half in (20, 60, 200):
        # Nearly cancelling pairs with a wide exponent range, in random order.
        a, b = np.ldexp(rng.uniform(0.5, 1, (2, half)), rng.integers(-8, 9, (2, half))).astype(F32)
        nudge = (1 + 2.0**-23 * rng.integers(0, 2, half)).astype(F32)
        order = rng.permutation(2 * half)
        x, y = np.append(a, a)[order], np.append(b, -b * nudge)[order]
        pairs = list(zip(x, y, strict=True))
        terms = [Fraction(float(p)) * Fraction(float(q)) for p, q in pairs]
        exact, magnitude = sum(terms), sum(map(abs, terms))
        gamma = x.size * unit / (1 - x.size * unit)
        bound = unit * abs(exact) + gamma**2 * magnitude
        assert magnitude > 10**6 * abs(exact)
        result = fp32.compensated_dot(x, y)
        assert type(result.hi) is type(result.lo) is F32
        assert abs(Fraction(float(result.hi)) - exact) <= bound
        plain = F32(0.0)
        for p, q in pairs:
            plain = plain + p * q
        assert type(plain) is F32 and abs(Fraction(float(plain)) - exact) > bound


def _damped_blocks(scene):
    parts = [part.astype(F32) for part in oracle.evaluate_jacobians(scene)]
    indices = scene.camera_index, scene.point_index, scene.camera_count, scene.point_count
    jacobian, _ = oracle.dense_weighted_system(scene)
    damping = (1e-2 * np.sum(jacobian**2, axis=0)).astype(F32)
    camera, point = np.split(damping, [scene.cameras.size])
    return fp32.LinearizedBlocks(*parts, *indices), camera.reshape(-1, 9), point.reshape(-1, 3)


def test_power_pcg_matches_a_dense_fp64_solve():
    jacobi, power = fp32.PreconditionerKind
    for scene in SCENES:
        system = _damped_blocks(scene)
        jacobian, residual = oracle.dense_weighted_system(scene)
        normal = jacobian.T @ jacobian + np.diag(np.append(*system[1:]).astype(F64))
        exact = np.linalg.solve(normal, -jacobian.T @ residual)
        camera, point = np.split(exact, [scene.cameras.size])
        iterations = []
        for kind, power_order in ((jacobi, 0), (power, 4), (power, 6), (power, 8)):
            result = fp32.solve_power_pcg(*system, kind, power_order)
            assert result.converged
            assert result.camera_step.dtype == result.point_step.dtype == F32
            assert _relative(result.camera_step.ravel(), camera) <= 1e-3
            assert _relative(result.point_step.ravel(), point) <= 1e-3
            iterations.append(result.iterations)
        assert max(iterations[1:]) <= iterations[0]


def test_working_arrays_stay_in_their_declared_precision():
    block, system = _landmark(SCENES[0], 0), _damped_blocks(SCENES[0])
    seen = {}

    def inspect(frame, event, argument):
        for value in (argument, *frame.f_locals.values()):
            if isinstance(value, np.ndarray | np.generic) and value.dtype.kind == "f":
                seen.setdefault(id(frame.f_globals), set()).add(value.dtype)

    previous = sys.getprofile()
    sys.setprofile(inspect)
    oracle.evaluate_normal_gradient(SCENES[0], HUBER)
    fp32.marginalize_landmark_qr(*block, 1.0)
    for kind in fp32.PreconditionerKind:
        fp32.solve_power_pcg(*system, kind)
    sys.setprofile(previous)
    assert seen[id(vars(oracle))] == {np.dtype(F64)}
    assert seen[id(vars(fp32))] == {np.dtype(F32)}
    assert fp32 not in vars(oracle).values() and oracle not in vars(fp32).values()


def _record(state, loss=HUBER, delta=1.0):
    return sota.SolverRecord(
        solver_kind=sota.SolverKind.CERES_CUDSS,
        solver_version="2.2.0",
        precision=sota.Precision.FP64,
        hardware="none: test record",
        thread_count=2,
        problem_sha256=text_io.problem_sha256(SCENES[0]),
        loss_kind=loss,
        huber_delta=delta,
        final_state=(state.cameras, state.points),
        reported_objective=_objective(state, loss, delta),
        iteration_count=10,
        wall_times_seconds=(1.0, 1.5),
        provenance=sota.Provenance.MEASURED_HARDWARE,
    )


def test_parity_contract_classifies_every_case(tmp_path):
    problem, v = SCENES[0], sota.ParityVerdict
    best = oracle.solve_reference_fp64(problem, HUBER).problem
    nudged = best.with_state(best.cameras, best.points + 1e-6)
    text = json.dumps(asdict(_record(best)), default=np.ndarray.tolist)
    reference = sota.SolverRecord(**json.loads(_stored(tmp_path / "record", text)))
    assert reference.solver_kind is sota.SolverKind.CERES_CUDSS
    assert reference.wall_times_seconds == (1.0, 1.5)
    ours = replace(reference, solver_kind=sota.SolverKind.IXAPTA_FP32)
    report = sota.verify_sota_parity(problem, _record(nudged), reference)
    first, second = _objective(nudged, HUBER), _objective(best, HUBER)
    assert report.passed and report.findings == ()
    assert (report.candidate_objective, report.reference_objective) == (first, second)
    assert report.relative_gap == (first - second) / second != 0.0

    for verdict, changes in (
        (v.UNVERIFIABLE, {"final_state": None}),
        (v.UNVERIFIABLE, {"final_state": (-best.cameras, best.points)}),
        (v.PROBLEM_MISMATCH, {"problem_sha256": "0" * 64}),
        (v.SYNTHETIC_PROVENANCE, {"provenance": sota.Provenance.SYNTHETIC_SCHEMA_FIXTURE}),
        (v.REPORTED_OBJECTIVE_MISMATCH, {"reported_objective": 0.99 * second}),
    ):
        for pair in ((replace(ours, **changes), reference), (ours, replace(reference, **changes))):
            outcome = sota.verify_sota_parity(problem, *pair)
            assert outcome.verdict is verdict and not outcome.passed
    worse = _record(best.with_state(best.cameras, best.points * 1.01))
    # Copying the reference's reported number cannot rescue a poor state.
    forged = replace(worse, reported_objective=second)
    for candidate, baseline, expected in (
        (worse, reference, (v.OUT_OF_TOLERANCE,)),
        (ours, worse, (v.REFERENCE_SUBOPTIMAL,)),
        (_record(best, L2), reference, (v.LOSS_MISMATCH,)),
        (_record(best, delta=2.0), reference, (v.LOSS_MISMATCH,)),
        (ours, ours, (v.NOT_A_BASELINE,)),
        (forged, reference, (v.REPORTED_OBJECTIVE_MISMATCH, v.OUT_OF_TOLERANCE)),
    ):
        assert sota.verify_sota_parity(problem, candidate, baseline).findings == expected

    below = math.nextafter(1e-4, 0.0)
    assert sota.classify_gap(below) is sota.classify_gap(-below) is v.PASS
    assert sota.classify_gap(1e-4) is sota.classify_gap(math.nan) is v.OUT_OF_TOLERANCE
    assert sota.classify_gap(-1e-4) is v.REFERENCE_SUBOPTIMAL


def test_record_schema():
    for change in (
        {"schema_version": 2},
        {"provenance": "estimated"},
        {"solver_version": "2.1.0"},
        {"problem_sha256": "abc"},
        {"wall_times_seconds": []},
        {"reported_objective": math.inf},
        {"thread_count": 0},
    ):
        _rejects(replace, _record(SCENES[0]), **change)
