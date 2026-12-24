import ast
import inspect
import re

import streamlit as st

from dbench.impls.prange import PARALLEL_LOOP, prange_source

from . import data_access as data

C_FUNCTION = {"stencil_slices": "stencil_loop", "matmul_at": "matmul_blas"}


def python_source(fn) -> str:
    """The function's text as it stands in the repository."""
    text = data.read_text(str(data.Path(inspect.getfile(fn)).relative_to(data.FIGURES_DIR.parent)))
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == fn.__name__)
    return ast.get_source_segment(text, node)


def c_source(name: str) -> str:
    """One function out of csrc/, found by its name and matched braces."""
    for path in sorted((data.FIGURES_DIR.parent / "csrc").glob("*.c")):
        text = path.read_text()
        m = re.search(rf"^[a-z][\w \*]*\b{name}\(", text, flags=re.M)
        if m:
            depth = 0
            for i in range(text.index("{", m.start()), len(text)):
                depth += {"{": 1, "}": -1}.get(text[i], 0)
                if depth == 0:
                    return text[m.start() : i + 1]
    return ""


def render():
    st.title("Code")
    st.caption("CPython, Numba and DOCC all receive exactly the function on the left. Nothing is hand-tuned for one of them.")
    variant = st.selectbox("Kernel", list(data.VARIANTS), format_func=data.label, key="kernel")
    v = data.VARIANTS[variant]
    if v.adapted_from:
        st.info(f"A rewrite of *{data.label(v.adapted_from)}*: {v.note}.")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Canonical source**")
        st.code(python_source(v.fn), language="python", wrap_lines=True)
    with right:
        tabs = ["C"] + (["Numba parallel"] if variant in PARALLEL_LOOP else []) + (["Original"] if v.adapted_from else [])
        for tab, name in zip(st.tabs(tabs), tabs):
            with tab:
                if name == "C":
                    base = v.adapted_from or variant
                    st.code(c_source(C_FUNCTION.get(base, base)) or "No C version.", language="c", wrap_lines=True)
                elif name == "Numba parallel":
                    st.caption("The canonical source with one loop header changed.")
                    st.code(prange_source(variant), language="python", wrap_lines=True)
                else:
                    st.code(python_source(data.VARIANTS[v.adapted_from].fn), language="python", wrap_lines=True)
