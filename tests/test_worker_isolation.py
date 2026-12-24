"""One bad measurement must never take the benchmark with it."""

import os
import time
from dataclasses import replace

import pytest

from dbench import orchestrator

JOB = {"variant": "hawkes_indexed", "impl": "python", "size_label": "tiny", "threads": 1}


def test_a_normal_worker(fast_config):
    row = orchestrator.run_worker(JOB, fast_config, 1)
    assert row["status"] == "ok" and row["verified"] and row["median_s"] > 0
    assert row["reference_impl"] == "python" and row["round"] == 1


def test_an_abort_is_a_row_not_an_exception(fast_config):
    row = orchestrator.run_worker(JOB, fast_config, 1, extra=["--self-test", "abort"])
    assert row["status"] == "crashed" and "SIGABRT" in row["error_excerpt"] and not row["verified"]


def test_a_hang_is_stopped(fast_config):
    t0 = time.perf_counter()
    row = orchestrator.run_worker(JOB, replace(fast_config, timeout_s=4), 1, extra=["--self-test", "hang"])
    assert row["status"] == "timeout" and time.perf_counter() - t0 < 20


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="Linux only")
def test_single_threaded_workers_are_pinned(fast_config):
    assert len(orchestrator.run_worker(JOB, fast_config, 1)["affinity"]) == 1


def test_job_list_explains_what_it_leaves_out(fast_config):
    jobs, skipped = orchestrator.job_list(replace(fast_config, sizes=["S", "M"]))
    reasons = {(r["variant"], r["impl"], r["size_label"]): r for r in skipped}
    assert reasons["hawkes_indexed", "numpy", "S"]["status"] == "n/a"
    assert reasons["stencil_loop", "python", "M"]["status"] == "skipped_too_slow"
    assert all(r["error_excerpt"] for r in skipped)
    assert not {(j["variant"], j["impl"], j["size_label"]) for j in jobs} & set(reasons)
