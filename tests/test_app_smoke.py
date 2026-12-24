import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from dbench import REPO_ROOT, RESULTS_DIR

PAGES = ["page_overview", "page_explorer", "page_compile", "page_correctness", "page_issues", "page_code", "page_about"]
needs_results = pytest.mark.skipif(not (RESULTS_DIR / "summary.csv").exists(), reason="no results/ yet: run the benchmark first")


def _page(name):
    import importlib

    importlib.import_module(f"app.{name}").render()


def run_page(name):
    at = AppTest.from_function(_page, args=(name,), default_timeout=90).run()
    assert not at.exception, at.exception
    return at


@needs_results
@pytest.mark.parametrize("name", PAGES)
def test_page_renders(name):
    assert run_page(name).title


@needs_results
def test_entry_point_renders():
    at = AppTest.from_file(str(REPO_ROOT / "streamlit_app.py"), default_timeout=90).run()
    assert not at.exception, at.exception


@needs_results
def test_explorer_handles_every_kernel():
    at = run_page("page_explorer")
    for option in at.selectbox(key="kernel").options:
        at.selectbox(key="kernel").select(option).run()
        assert not at.exception, option


@needs_results
def test_explorer_never_shows_a_speed_for_a_wrong_result():
    at = run_page("page_explorer")
    at.selectbox(key="kernel").select("Hawkes, carried scalar").run()
    assert len(at.error) == 1 and "DOCC sequential" in at.error[0].value and "the result is wrong" in at.error[0].value


@needs_results
def test_issues_page_lists_every_issue():
    at = run_page("page_issues")
    table = at.dataframe[0].value
    assert table["Issue"].tolist() == list(range(1, 11)) and set(table["0.9.0"]) == {"still there"}
    assert "<!--" not in "".join(m.value for m in at.markdown)


@needs_results
def test_code_page_finds_source_for_every_variant():
    at = run_page("page_code")
    for option in at.selectbox(key="kernel").options:
        at.selectbox(key="kernel").select(option).run()
        assert not at.exception, option
        assert at.code[0].value.startswith("def ")


def test_sample_timings_load_and_summarise():
    from dbench import analysis

    df = pd.read_csv(RESULTS_DIR / "sample_timings.csv", keep_default_na=False, na_values=[""])
    df["verified"] = df["verified"].astype(str).str.lower().eq("true")
    summary = analysis.summarise(df)
    assert len(summary) == len(df) and summary["verified"].any()


def test_app_does_not_import_a_compiler():
    """Streamlit Cloud installs requirements.txt only, which has neither Numba nor DOCC."""
    import subprocess
    import sys

    code = ("import sys; sys.modules['numba'] = sys.modules['docc'] = sys.modules['scipy'] = None; "
            "from app import " + ", ".join(PAGES))
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
