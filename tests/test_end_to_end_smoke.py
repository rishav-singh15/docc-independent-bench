import json
import subprocess
import sys
import time

import pandas as pd
import pytest

from dbench import REPO_ROOT

OUTPUTS = ["timings.csv", "summary.csv", "speedups.csv", "correctness.csv", "correctness_matrix.csv", "break_even.csv",
           "headline.json", "env.json", "run_manifest.json", "raw/tiny.jsonl"]


def bench(out, *extra):
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "scripts/run_bench.py", "--config", "configs/tiny.yaml", "--output-dir", str(out), *extra],
                       cwd=REPO_ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    assert all((out / name).exists() for name in OUTPUTS)
    return pd.read_csv(out / "timings.csv", keep_default_na=False), time.perf_counter() - t0


def test_a_small_slice_of_the_benchmark(tmp_path):
    df, seconds = bench(tmp_path, "--kernels", "hawkes_indexed", "stencil_loop", "--impls", "python", "numpy", "numba")
    assert seconds < 120
    ran = df[df["status"] == "ok"]
    assert len(ran) == 5 and (ran["verified"].astype(str) == "True").all()
    assert set(json.loads((tmp_path / "headline.json").read_text())) >= {"docc_version", "correct", "text"}


def test_extra_rounds_are_added_not_mixed_up(tmp_path):
    what = ("--kernels", "hawkes_indexed", "--impls", "python", "numba")
    before, _ = bench(tmp_path, *what)
    after, _ = bench(tmp_path, *what, "--append", "--rounds", "2")
    assert after.iloc[: len(before)].equals(before)
    # python is timed for context in round 1 only
    assert after.iloc[len(before) :][["impl", "round"]].values.tolist() == [["numba", 2], ["numba", 3]]
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert [e["rounds_run"] for e in manifest["extra_rounds"]] == [2] and manifest["rounds_run"] == 1
    assert len((tmp_path / "raw" / "tiny.jsonl").read_text().splitlines()) == len(after)


@pytest.mark.slow
def test_the_whole_tiny_configuration(tmp_path, docc_ready):
    df, _ = bench(tmp_path)
    others = df[~df["impl"].str.startswith("docc") & ~df["status"].isin(["n/a", "skipped_too_slow"])]
    assert (others["status"] == "ok").all()
