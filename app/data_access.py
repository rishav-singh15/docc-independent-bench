"""Cached loaders and small shared helpers. The app reads files; it never runs a kernel."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dbench import ARTIFACTS_DIR, FIGURES_DIR, REPO_ROOT, RESULTS_DIR
from dbench.config import IMPL_LABELS, IMPLS, SIZE_ORDER
from dbench.kernels import VARIANT_LABELS, VARIANTS

STATUS = {
    "ok": "✓ verified", "incorrect": "✗ incorrect", "compile_error": "⚠ compile error", "crashed": "💥 crashed",
    "runtime_error": "⚠ runtime error", "timeout": "⏱ timed out", "n/a": "– does not apply",
    "unavailable": "– not installed", "skipped_too_slow": "– skipped, too slow",
}
COLOURS = {
    "docc_seq": "#257de0", "docc_none": "#84b9f3", "docc_seq_nonorm": "#1757ac", "docc_seq_strict": "#519ced", "docc_omp": "#0f4a96",
    "numba": "#8a8a8a", "numba_fast": "#f47230", "numba_par": "#a8480f",
    "c_O3": "#8fdccb", "c_O3_fast": "#00b894", "c_O3_omp": "#00705a", "numpy": "#5b5b5b", "python": "#c2c2c2",
}
SYMBOLS = {"docc_seq": "circle", "docc_none": "cross", "docc_seq_nonorm": "star", "docc_seq_strict": "x", "docc_omp": "circle", "numba": "square",
           "numba_fast": "square", "numba_par": "square", "c_O3": "diamond", "c_O3_fast": "diamond", "c_O3_omp": "diamond",
           "numpy": "triangle-up", "python": "triangle-down"}


@st.cache_data
def read_csv(name: str) -> pd.DataFrame:
    path = RESULTS_DIR / name
    df = pd.read_csv(path, keep_default_na=False, na_values=[""]) if path.exists() else pd.DataFrame()
    if "verified" in df:
        df["verified"] = df["verified"].astype(str).str.lower().eq("true")
    return df


@st.cache_data
def read_json(name: str) -> dict:
    path = RESULTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data
def read_text(relative: str) -> str:
    path = REPO_ROOT / relative
    return path.read_text(errors="replace") if path.exists() else ""


def summary() -> pd.DataFrame:
    df = read_csv("summary.csv")
    if df.empty:
        st.info("No results yet. Run `python scripts/run_bench.py --config configs/default.yaml` first.")
        st.stop()
    return df


def label(variant: str) -> str:
    return VARIANT_LABELS.get(variant, variant)


def impl_label(impl: str) -> str:
    return IMPL_LABELS.get(impl, impl)


def seconds(x: float) -> str:
    """A duration with a unit a person would choose."""
    if x is None or pd.isna(x):
        return "–"
    for scale, unit in ((1, "s"), (1e-3, "ms"), (1e-6, "µs"), (1e-9, "ns")):
        if x >= scale:
            return f"{x / scale:.3g} {unit}"
    return f"{x * 1e9:.2g} ns"


def style(fig, height: int):
    """Quiet axes, no decoration; colours follow Streamlit's light or dark theme."""
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hoverlabel=dict(font_size=13),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
    fig.update_xaxes(zeroline=False, gridwidth=1)
    fig.update_yaxes(zeroline=False)
    return fig


__all__ = ["ARTIFACTS_DIR", "COLOURS", "FIGURES_DIR", "IMPLS", "Path", "SIZE_ORDER", "STATUS", "SYMBOLS", "VARIANTS", "impl_label",
           "label", "read_csv", "read_json", "read_text", "seconds", "style", "summary"]
