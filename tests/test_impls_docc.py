"""Hold DOCC to what it did on the recorded version.

A kernel that DOCC gets wrong is a strict expected failure. When a release fixes the bug, the test passes
unexpectedly, pytest reports it as a failure, and the expectation (and the README) can be updated.
"""

import json
import subprocess
import sys

import pytest

from dbench import REPO_ROOT, RESULTS_DIR, impls, orchestrator
from dbench.config import DOCC_IMPLS
from dbench.kernels import VARIANTS

PATH = RESULTS_DIR / "docc_expectations.json"
EXPECTED = json.loads(PATH.read_text()) if PATH.exists() else {"status": {}, "repro": {}, "docc_version": "?"}
REPROS = sorted((REPO_ROOT / "repro").glob("issue_*.py"))


def cases():
    for name, per_impl in EXPECTED["status"].items():
        for impl, status in per_impl.items():
            why = f"{status} on docc-compiler {EXPECTED['docc_version']}, see {EXPECTED['repro'].get(name, 'ISSUES_FOUND.md')}"
            marks = [] if status == "ok" else [pytest.mark.xfail(strict=True, reason=why)]
            yield pytest.param(name, impl, marks=marks, id=f"{name}-{impl}")


@pytest.mark.skipif(not EXPECTED["status"], reason="no results/docc_expectations.json yet: run `make smoke`")
def test_expectations_cover_every_variant():
    assert set(EXPECTED["status"]) == set(VARIANTS)


@pytest.mark.parametrize("name, impl", cases())
def test_against_the_reference(name, impl, docc_ready, fast_config):
    job = {"variant": name, "impl": impl, "size_label": "tiny", "threads": 1}
    row = orchestrator.run_worker(job, fast_config, 1, artifacts=None)      # its own process: DOCC may abort
    assert row["status"] == "ok", row["error_excerpt"]


@pytest.mark.parametrize("script", [
    pytest.param(p, id=p.stem, marks=pytest.mark.xfail(strict=True, reason="open issue, see ISSUES_FOUND.md"))
    for p in REPROS])
def test_reported_issue_is_fixed(script, docc_ready, tmp_path, monkeypatch):
    monkeypatch.setenv("DOCC_TMP", str(tmp_path))
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    if r.returncode not in (0, 1):
        pytest.exit(f"{script.name} itself is broken:\n{r.stdout}{r.stderr[-2000:]}")
    assert r.returncode == 0, r.stdout


def test_missing_compiler_is_reported_not_fatal(monkeypatch):
    pytest.importorskip("docc")
    monkeypatch.setenv("DOCC_BACKEND_COMPILER", "a-compiler-that-is-not-installed")
    with pytest.raises(impls.Unavailable, match="not found"):
        impls.build("fir_bank", "docc_seq")


def test_strict_options_are_limited_to_known_ones():
    pytest.importorskip("docc")
    from dbench.impls.docc_impl import _option_names, options_for

    for impl in DOCC_IMPLS:
        assert set(options_for(impl)) <= _option_names()
