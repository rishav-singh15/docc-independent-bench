import numpy as np
import pytest

from dbench import inputs
from dbench.kernels.bundle_adjust import rodrigues


def test_hawkes_simulator_is_stationary_and_ordered():
    p = inputs.HAWKES_1
    t = inputs.simulate_hawkes(100_000, p["mu"], p["alpha"], p["beta"], seed=0)
    assert len(t) == 100_000 and np.all(np.diff(t) > 0)
    assert len(t) / t[-1] == pytest.approx(p["mu"] / (1 - p["alpha"]), rel=0.05)


def test_hawkes_simulator_is_deterministic_and_seeded():
    a = inputs.simulate_hawkes(500, 1.0, 0.6, 2.0, seed=1)
    assert np.array_equal(a, inputs.simulate_hawkes(500, 1.0, 0.6, 2.0, seed=1))
    assert not np.array_equal(a, inputs.simulate_hawkes(500, 1.0, 0.6, 2.0, seed=2))


def test_supercritical_process_is_refused():
    with pytest.raises(ValueError, match="branching ratio"):
        inputs.simulate_hawkes(10, 1.0, 1.1, 2.0, seed=0)


def test_bal_parser_reads_a_small_file_exactly():
    cams = np.arange(18.0).reshape(2, 9) / 7
    pts = -np.arange(9.0).reshape(3, 3) / 3
    obs = [(0, 0, 1.5, -2.5), (1, 0, 0.25, 4.0), (0, 1, -3.0, 1e-3), (1, 2, 8.0, 9.0)]
    lines = ["2 3 4"] + [f"{c} {p}     {u!r} {v!r}" for c, p, u, v in obs]
    lines += [repr(float(x)) for x in np.concatenate([cams.ravel(), pts.ravel()])]
    b = inputs.parse_bal("\n".join(lines) + "\n")
    assert np.array_equal(b["cams"], cams) and np.array_equal(b["pts"], pts)
    assert b["cam_idx"].tolist() == [0, 1, 0, 1] and b["pt_idx"].tolist() == [0, 0, 1, 2]
    assert b["cam_idx"].dtype == np.int64
    assert np.array_equal(b["uv"], [o[2:] for o in obs])


def test_truncated_bal_file_is_refused():
    with pytest.raises(ValueError, match="expected"):
        inputs.parse_bal("1 1 1\n0 0 1.0 2.0\n0.0\n")


def test_synthetic_cameras_see_every_point():
    b = inputs.synthetic_bal(2_000, seed=0)
    C, X = b["cams"][b["cam_idx"]], b["pts"][b["pt_idx"]]
    P = np.einsum("nij,nj->ni", rodrigues(C[:, :3]), X) + C[:, 3:6]
    assert np.all(P[:, 2] < 0)                      # BAL cameras look down -z
    assert np.all(np.linalg.norm(X, axis=1) <= 1)
    per_point = b["cam_idx"].reshape(-1, 4)
    assert all(len(set(row)) == 4 for row in per_point.tolist())


def test_many_camera_problem_also_uses_distinct_cameras():
    b = inputs.synthetic_bal(40_000, seed=0)        # 80 cameras: the other sampling branch
    assert len(b["cams"]) == 80 and b["cam_idx"].max() < 80
    assert np.all(np.diff(b["cam_idx"].reshape(-1, 4), axis=1) > 0)


def test_real_events_loader(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("t\n5.0\n6.5\n9.0\n")
    assert inputs.load_real_events(path).tolist() == [0.0, 1.5, 4.0]
    path.write_text("t\n5.0\n5.0\n")
    with pytest.raises(ValueError, match="strictly increasing"):
        inputs.load_real_events(path)
