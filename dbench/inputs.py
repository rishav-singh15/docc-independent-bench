"""Benchmark inputs: seeded generators, an Ogata-thinning Hawkes simulator and a BAL parser.

Everything here is deterministic given a seed. Large arrays are cached under data/cache/ so that every
worker process reads exactly the same bytes and spends no time regenerating them.
"""

from __future__ import annotations

import bz2
import urllib.request
from pathlib import Path

import numpy as np

from . import CACHE_DIR, RAW_DATA_DIR
from .config import FIR_FILTERS, FIR_TAPS, SIZES, STENCIL_SWEEPS

BAL_URL = "https://grail.cs.washington.edu/projects/bal/data/ladybug/problem-49-7776-pre.txt.bz2"
BAL_FILE = RAW_DATA_DIR / "bal" / "problem-49-7776-pre.txt.bz2"
EVENTS_FILE = RAW_DATA_DIR / "events.csv"

# Hawkes parameters. alpha is the branching ratio (expected children per event), so it must stay below 1.
HAWKES_1 = dict(mu=1.0, alpha=0.6, beta=2.0)
HAWKES_4 = dict(mu=1.0, alpha=(0.2, 0.15, 0.1, 0.1), beta=(10.0, 1.0, 0.1, 0.01))


def _cached(name: str, make) -> dict[str, np.ndarray]:
    """Load data/cache/<name>.npz, creating it with make() -> dict on first use."""
    path = CACHE_DIR / f"{name}.npz"
    if not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **make())
        tmp.replace(path)
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# Hawkes processes
# ---------------------------------------------------------------------------
def simulate_hawkes(n: int, mu: float, alpha, beta, seed: int, burn: int = 10_000) -> np.ndarray:
    """n event times of a stationary Hawkes process with kernel sum_k alpha_k beta_k exp(-beta_k s).

    Ogata's thinning: between events the intensity only decays, so its current value is a valid upper
    bound for proposing the next candidate, which is then kept with probability lambda(t) / bound.
    The process starts from an empty history, so the first `burn` events are thrown away.
    """
    import numba

    @numba.njit
    def thin(total, mu, alpha, beta, seed):
        np.random.seed(seed)
        excitation = np.zeros(alpha.size)       # alpha_k beta_k sum_j exp(-beta_k (t - t_j))
        out = np.empty(total)
        t, i = 0.0, 0
        while i < total:
            bound = mu + excitation.sum()
            wait = np.random.exponential(1.0 / bound)
            t += wait
            for k in range(alpha.size):
                excitation[k] *= np.exp(-beta[k] * wait)
            if np.random.random() * bound <= mu + excitation.sum():
                out[i] = t
                i += 1
                for k in range(alpha.size):
                    excitation[k] += alpha[k] * beta[k]
        return out

    alpha = np.atleast_1d(np.asarray(alpha, dtype=np.float64))
    beta = np.atleast_1d(np.asarray(beta, dtype=np.float64))
    if alpha.sum() >= 1.0:
        raise ValueError("branching ratio must be below 1 for a stationary process")
    t = thin(n + burn, float(mu), alpha, beta, seed)
    return t[burn:] - t[burn - 1] if burn else t


def hawkes_events(size: str, seed: int, multi: bool) -> tuple[np.ndarray, float]:
    """Event times and the end of the observation window for K1 (multi=False) or K2 (multi=True)."""
    if size == "real":
        t = load_real_events()
    else:
        n = SIZES["hawkes_multi" if multi else "hawkes"][size]
        p = HAWKES_4 if multi else HAWKES_1
        name = f"hawkes{'4' if multi else '1'}_n{n}_seed{seed}"
        t = _cached(name, lambda: {"t": simulate_hawkes(n, p["mu"], p["alpha"], p["beta"], seed)})["t"]
    return t, float(t[-1] + 1.0)


def load_real_events(path: Path | None = None) -> np.ndarray:
    """Optional: event times in seconds from data/raw/events.csv, column `t`, strictly increasing."""
    path = path or EVENTS_FILE
    data = np.genfromtxt(path, delimiter=",", names=True)
    t = np.ascontiguousarray(np.atleast_1d(data["t"]).astype(np.float64))
    if not np.all(np.diff(t) > 0):
        raise ValueError(f"{path}: column t must be strictly increasing")
    return t - t[0]


# ---------------------------------------------------------------------------
# Bundle adjustment
# ---------------------------------------------------------------------------
def parse_bal(text: str) -> dict[str, np.ndarray]:
    """Parse the BAL text format (Agarwal et al., 2010).

    Header `n_cams n_pts n_obs`; n_obs lines `cam pt u v`; then 9 values per camera (angle-axis,
    translation, f, k1, k2) and 3 per point, one value per line.
    """
    tokens = text.split()
    n_cams, n_pts, n_obs = (int(v) for v in tokens[:3])
    expected = 3 + 4 * n_obs + 9 * n_cams + 3 * n_pts
    if len(tokens) != expected:
        raise ValueError(f"BAL file has {len(tokens)} values, expected {expected}")
    obs = np.array(tokens[3 : 3 + 4 * n_obs], dtype=np.float64).reshape(n_obs, 4)
    params = np.array(tokens[3 + 4 * n_obs :], dtype=np.float64)
    return {
        "cams": params[: 9 * n_cams].reshape(n_cams, 9).copy(),
        "pts": params[9 * n_cams :].reshape(n_pts, 3).copy(),
        "cam_idx": obs[:, 0].astype(np.int64),
        "pt_idx": obs[:, 1].astype(np.int64),
        "uv": obs[:, 2:].copy(),
    }


def fetch_ladybug(download: bool = True) -> Path | None:
    """Path to the BAL Ladybug problem, downloading it on first use. None if it cannot be had."""
    if BAL_FILE.exists():
        return BAL_FILE
    if download:
        try:
            with urllib.request.urlopen(BAL_URL, timeout=60) as r:
                payload = r.read()
            parse_bal(bz2.decompress(payload).decode())     # refuse to keep a broken download
            BAL_FILE.parent.mkdir(parents=True, exist_ok=True)
            BAL_FILE.write_bytes(payload)
            return BAL_FILE
        except Exception as exc:                            # offline is a normal way to run this
            print(f"BAL download failed ({type(exc).__name__}: {exc})")
    print(
        "Optional: download problem-49-7776-pre.txt.bz2 from the BAL project page and place it in "
        "data/raw/bal/. Continuing with synthetic bundle-adjustment problems."
    )
    return None


def synthetic_bal(n_obs: int, seed: int, obs_per_point: int = 4) -> dict[str, np.ndarray]:
    """A BAL-shaped problem: cameras on a sphere of radius 10 looking at a unit ball of points.

    BAL cameras look down their own -z axis, so a point in front of a camera has P_z < 0.
    """
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    n_pts = n_obs // obs_per_point
    n_obs = n_pts * obs_per_point
    n_cams = max(8, n_obs // 500)

    # Unit ball, uniform in volume
    direction = rng.normal(size=(n_pts, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    pts = direction * rng.random((n_pts, 1)) ** (1.0 / 3.0)

    # Camera centres on the sphere. The rows of `look` are the camera axes in world coordinates; its z
    # axis points away from the origin, so the camera looks at the origin along -z.
    centre = rng.normal(size=(n_cams, 3))
    centre *= 10.0 / np.linalg.norm(centre, axis=1, keepdims=True)
    z = centre / 10.0
    helper = np.where(np.abs(z[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    look = np.stack([x, np.cross(z, x), z], axis=1)
    jitter = Rotation.from_rotvec(rng.normal(scale=0.02, size=(n_cams, 3)))   # small pointing error
    rot = jitter * Rotation.from_matrix(look)

    cams = np.empty((n_cams, 9))
    cams[:, 0:3] = rot.as_rotvec()
    cams[:, 3:6] = -rot.apply(centre)                       # t = -R C
    cams[:, 6] = rng.uniform(400.0, 600.0, n_cams)
    cams[:, 7] = rng.uniform(-1e-2, 1e-2, n_cams)
    cams[:, 8] = rng.uniform(-1e-4, 1e-4, n_cams)

    # Four distinct cameras per point, observations grouped by point as in the real files
    keys = rng.random((n_pts, n_cams)) if n_cams <= 64 else None
    if keys is not None:
        cam_idx = np.argpartition(keys, obs_per_point, axis=1)[:, :obs_per_point]
    else:
        first = rng.integers(0, n_cams, size=(n_pts, 1))
        steps = rng.integers(1, n_cams // obs_per_point, size=(n_pts, obs_per_point - 1))
        cam_idx = np.concatenate([first, first + np.cumsum(steps, axis=1)], axis=1) % n_cams
    cam_idx = np.sort(cam_idx, axis=1).reshape(-1).astype(np.int64)
    pt_idx = np.repeat(np.arange(n_pts, dtype=np.int64), obs_per_point)

    from .kernels.bundle_adjust import project_vectorised

    uv = project_vectorised(cams[cam_idx], pts[pt_idx]) + rng.normal(scale=0.5, size=(n_obs, 2))
    return {"cams": cams, "pts": pts, "cam_idx": cam_idx, "pt_idx": pt_idx, "uv": uv}


def bal_problem(size: str, seed: int) -> dict[str, np.ndarray]:
    if size == "ladybug":
        path = fetch_ladybug(download=False)
        if path is None:
            raise FileNotFoundError(BAL_FILE)
        return _cached("bal_ladybug", lambda: parse_bal(bz2.decompress(path.read_bytes()).decode()))
    n_obs = SIZES["ba"][size]
    return _cached(f"bal_synth_n{n_obs}_seed{seed}", lambda: synthetic_bal(n_obs, seed))


# ---------------------------------------------------------------------------
# Dense kernels
# ---------------------------------------------------------------------------
def stencil_grid(size: str, seed: int) -> tuple[np.ndarray, int]:
    n = SIZES["stencil"][size]
    return np.random.default_rng(seed).random((n, n)), STENCIL_SWEEPS[size]


def matmul_pair(size: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    n = SIZES["matmul"][size]
    rng = np.random.default_rng(seed)
    return rng.random((n, n)), rng.random((n, n))


def fir_problem(size: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A bank of windowed-sinc band-pass filters (the SSVEP/EEG use case) and a noisy signal."""
    nx = SIZES["fir"][size]
    k = np.arange(FIR_TAPS) - (FIR_TAPS - 1) / 2.0
    edges = np.linspace(0.02, 0.45, FIR_FILTERS + 1)
    h = np.stack([
        (2 * hi * np.sinc(2 * hi * k) - 2 * lo * np.sinc(2 * lo * k)) * np.hamming(FIR_TAPS)
        for lo, hi in zip(edges[:-1], edges[1:])
    ])
    rng = np.random.default_rng(seed)
    n = np.arange(nx)
    x = np.sin(2 * np.pi * 0.05 * n) + 0.5 * np.sin(2 * np.pi * 0.21 * n) + rng.normal(size=nx)
    return h, x
