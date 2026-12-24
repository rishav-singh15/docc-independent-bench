import gc
import time

import pytest

from dbench.timing import measure


def test_measures_a_known_duration():
    r = measure(lambda: time.sleep(0.002), warmup=1, min_repeats=20, max_repeats=50, min_total_s=0.0)
    assert 0.002 <= r["median_s"] <= 0.004
    assert r["n_repeats"] == 20 and r["min_s"] <= r["median_s"] and r["iqr_s"] >= 0


def test_keeps_going_until_enough_time_has_been_measured():
    r = measure(lambda: time.sleep(0.001), warmup=0, min_repeats=2, max_repeats=1000, min_total_s=0.03)
    assert sum(r["samples_s"]) >= 0.03 and r["n_repeats"] > 10


def test_max_repeats_wins():
    assert measure(lambda: None, warmup=0, min_repeats=5, max_repeats=7, min_total_s=10.0)["n_repeats"] == 7


def test_setup_runs_before_every_call_and_is_not_timed():
    log = []
    r = measure(lambda: log.append("call"), warmup=2, min_repeats=3, max_repeats=3, min_total_s=0,
                setup=lambda: (log.append("setup"), time.sleep(0.002)))
    assert log == ["setup", "call"] * 5
    assert r["median_s"] < 0.001


def test_garbage_collector_is_off_during_and_restored_after():
    seen = []
    measure(lambda: seen.append(gc.isenabled()), warmup=0, min_repeats=2, max_repeats=2, min_total_s=0)
    assert seen == [False, False] and gc.isenabled()


def test_garbage_collector_is_restored_after_an_error():
    def boom():
        raise RuntimeError

    with pytest.raises(RuntimeError):
        measure(boom)
    assert gc.isenabled()
