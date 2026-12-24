import math

import numpy as np
import pandas as pd
import pytest

from dbench import analysis


def timing_rows(variant, impl, medians, status="ok", size="M", threads=1, compile_s=0.5):
    return [{"kernel": "fir", "variant": variant, "impl": impl, "size_label": size, "n": 10, "threads": threads,
             "round": r + 1, "status": status, "first_call_s": compile_s + m, "compile_s": compile_s, "build_s": 0.0,
             "median_s": m, "iqr_s": 0.01 * m, "min_s": 0.99 * m, "mean_s": m, "n_repeats": 20,
             "verified": status == "ok", "max_abs_err": 0.0, "max_rel_err": 0.0, "ulp_max": 0.0, "reference_impl": "scipy",
             "tol_class": "strict", "docc_options": "", "error_excerpt": ""} for r, m in enumerate(medians)]


def make(rows_by_impl, seed=0):
    rng = np.random.default_rng(seed)
    rows, samples = [], {}
    for impl, medians in rows_by_impl.items():
        rows += timing_rows("fir_bank", impl, medians)
        samples["fir_bank", impl, "M", 1] = [m * rng.lognormal(0, 0.02, 30) for m in medians]
    return pd.DataFrame(rows), samples


def test_identical_timings_give_a_speedup_of_one():
    timings, samples = make({"numba": [1.0, 1.0, 1.0], "docc_seq": [1.0, 1.0, 1.0]})
    s = analysis.speedups(analysis.summarise(timings, samples), samples).iloc[0]
    assert s["speedup"] == pytest.approx(1.0) and s["ci_low"] < 1 < s["ci_high"]


def test_a_real_difference_is_detected_with_the_right_sign():
    timings, samples = make({"numba": [2.0, 2.0, 2.0], "docc_seq": [1.0, 1.0, 1.0]})
    s = analysis.speedups(analysis.summarise(timings, samples), samples).iloc[0]
    assert s["speedup"] == pytest.approx(2.0) and s["ci_low"] > 1.8


@pytest.mark.parametrize("m", [1, 2, 5, 20, 31])
def test_the_shortcut_for_resampled_medians_matches_resampling(m):
    rng = np.random.default_rng(0)
    x = rng.lognormal(0, 0.5, m)
    slow = np.median(x[rng.integers(0, m, size=(40_000, m))], axis=1)
    fast = analysis.resampled_medians(x, rng, 40_000)
    # both are discrete, so compare how much probability lies at or below each value they can take
    values = np.unique(np.concatenate([slow, fast]))
    below = [np.searchsorted(np.sort(d), values * (1 + 1e-12), side="right") / 40_000 for d in (slow, fast)]
    assert np.abs(below[0] - below[1]).max() < 0.015


def test_rounds_that_disagree_widen_the_interval():
    def width(medians):
        timings, samples = make({"numba": [1.0, 1.0, 1.0], "docc_seq": medians})
        s = analysis.speedups(analysis.summarise(timings, samples), samples).iloc[0]
        return s["ci_high"] - s["ci_low"]

    assert width([0.8, 1.0, 1.25]) > 5 * width([1.0, 1.0, 1.0])


def test_incorrect_rows_never_become_speedups():
    timings, samples = make({"numba": [1.0], "docc_seq": [0.1]})
    timings.loc[timings["impl"] == "docc_seq", ["status", "verified"]] = ["incorrect", False]
    summary = analysis.summarise(timings, samples)
    assert analysis.speedups(summary, samples).empty
    assert summary.set_index("impl").loc["docc_seq", "median_s"] == pytest.approx(0.1)      # still on record


def test_one_bad_round_disqualifies_the_group():
    timings, samples = make({"docc_seq": [1.0, 1.0, 1.0]})
    timings.loc[1, ["status", "verified"]] = ["incorrect", False]
    row = analysis.summarise(timings, samples).iloc[0]
    assert row["status"] == "incorrect" and not row["verified"]


def test_adapted_variants_borrow_the_original_c_baseline():
    rows = timing_rows("hawkes_carried", "c_O3", [2.0]) + timing_rows("hawkes_carried_adapt1", "docc_seq", [1.0])
    s = analysis.speedups(analysis.summarise(pd.DataFrame(rows)), {}, baseline="c_O3")
    assert s.iloc[0]["variant"] == "hawkes_carried_adapt1" and s.iloc[0]["speedup"] == pytest.approx(2.0)


def test_noise_counts_whole_processes():
    timings, _ = make({"numba": [1.0, 1.0, 2.0], "docc_seq": [1.0, 1.1, 1.2]})
    noise = analysis.machine_noise(timings)
    assert noise["processes"] == 6 and noise["slow_share"] == pytest.approx(1 / 6) and noise["slow_share_worst_round"] == pytest.approx(0.5)


def test_extra_rounds_count_towards_the_description_of_the_run():
    manifest = {"n_measurements": 10, "wall_min": 5.0, "rounds_run": 3, "started": "2026-12-24T10:00:00"}
    assert analysis.describe_run(manifest) == "10 measurements in 5 minutes on 2026-12-24: 3 rounds of everything"
    manifest["extra_rounds"] = [{"n_measurements": 4, "wall_min": 2.0}]
    assert analysis.describe_run(manifest).startswith("14 measurements in 7 minutes on 2026-12-24: 3 rounds of everything, plus")


def test_break_even():
    assert analysis.break_even_calls(1.0, 0.3, 0.1) == pytest.approx(5.0)
    assert math.isinf(analysis.break_even_calls(1.0, 0.1, 0.3))
    timings, samples = make({"numpy": [0.3], "docc_seq": [0.1]})
    table = analysis.break_even(analysis.summarise(timings, samples), "docc_seq")
    assert table.iloc[0]["break_even_calls"] == pytest.approx(0.5 / 0.2)


def test_correctness_matrix_reports_the_worst_status():
    rows = timing_rows("fir_bank", "docc_seq", [1.0], size="S") + timing_rows("fir_bank", "docc_seq", [1.0], "crashed")
    assert analysis.correctness_matrix(pd.DataFrame(rows)).loc["fir_bank", "docc_seq"] == "crashed"


def test_geometric_mean():
    assert analysis.geomean([0.5, 2.0]) == pytest.approx(1.0)
    assert math.isnan(analysis.geomean([]))


def test_thread_scaling_needs_both_measurements():
    rows = timing_rows("fir_bank", "docc_omp", [2.0]) + timing_rows("fir_bank", "docc_omp", [1.0], threads=2) + \
        timing_rows("fir_bank", "c_O3_omp", [1.0], threads=2)
    table = analysis.thread_scaling(analysis.summarise(pd.DataFrame(rows)))
    assert table["impl"].tolist() == ["docc_omp"] and table["scaling"].iloc[0] == pytest.approx(2.0)
