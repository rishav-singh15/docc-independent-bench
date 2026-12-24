import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dbench.analysis import break_even_calls

from . import data_access as data


def render():
    df = data.summary()
    df = df[(df["threads"] == 1) & df["median_s"].notna()]
    st.title("Compile cost and break-even")
    st.caption("A compiled kernel starts in debt. This page asks how many calls it takes to pay that back.")

    a, b, c, d = st.columns([3, 1.4, 2, 2])
    good = df[df["verified"]]
    jit = [i for i in data.IMPLS if i.startswith(("numba", "docc")) and i in set(good["impl"])]
    variants = [v for v in data.VARIANTS if v in set(good.loc[good["impl"].isin(jit), "variant"])]
    variant = a.selectbox("Kernel", variants, index=variants.index("fir_bank") if "fir_bank" in variants else 0, format_func=data.label, key="kernel")
    rows = good[good["variant"] == variant]
    sizes = [s for s in data.SIZE_ORDER if s in set(rows["size_label"])]
    size = b.selectbox("Size", sizes, index=sizes.index("M") if "M" in sizes else 0, key="size")
    here = rows[rows["size_label"] == size].set_index("impl")
    compiled = [i for i in jit if i in here.index]
    impl = c.selectbox("Compiled", compiled, index=compiled.index("docc_seq") if "docc_seq" in compiled else 0, format_func=data.impl_label, key="impl")
    others = [i for i in data.IMPLS if i in here.index and i != impl]
    preferred = next((i for i in ("numpy", "python", "numba_fast") if i in others), None)
    if preferred is None:
        st.info("Nothing to compare with at this size.")
        return
    base = d.selectbox("Compared with", others, index=others.index(preferred), format_func=data.impl_label, key="base")
    calls = 10 ** st.slider("Number of calls (powers of ten)", 0.0, 6.0, 2.0, 0.1, format="10^%.1f", key="calls")

    def cost(name, n):
        compile_s = float(here.loc[name, "compile_s"]) if name.startswith(("numba", "docc")) else 0.0
        return compile_s + n * float(here.loc[name, "median_s"])

    gain = float(here.loc[base, "median_s"]) - float(here.loc[impl, "median_s"])
    debt = cost(impl, 0) - cost(base, 0)
    n_star = break_even_calls(debt, float(here.loc[base, "median_s"]), float(here.loc[impl, "median_s"])) if debt > 0 else (0 if gain > 0 else math.inf)
    x, y, z = st.columns(3)
    x.metric(f"{data.impl_label(impl)}, {calls:,.0f} calls", data.seconds(cost(impl, calls)), border=True)
    y.metric(f"{data.impl_label(base)}, {calls:,.0f} calls", data.seconds(cost(base, calls)), border=True)
    z.metric("Break-even", "never" if math.isinf(n_star) else f"{max(1, math.ceil(n_star)):,} calls", border=True,
             help="Calls after which compile time plus runtime falls below the alternative. 'Never' means the compiled kernel is not faster per call.")

    ns = np.logspace(0, 6, 200)
    fig = go.Figure()
    for name in (impl, base):
        total = [cost(name, n) for n in ns]
        fig.add_scatter(x=ns, y=total, mode="lines", name=data.impl_label(name), line=dict(color=data.COLOURS[name], width=2.5),
                        text=[data.seconds(t) for t in total], hovertemplate="%{text} for %{x:,.0f} calls")
    fig.add_vline(x=calls, line=dict(color="#666666", width=1))
    # Plotly wants the logarithm here, and only here; add_vline's own annotation gets this wrong on a log axis
    fig.add_annotation(x=math.log10(calls), y=1, yref="paper", text="your number of calls", showarrow=False, yanchor="top",
                       xanchor="left" if calls < 1e4 else "right")
    if 1 <= n_star <= 1e6:
        fig.add_scatter(x=[n_star], y=[cost(impl, n_star)], mode="markers", name="break-even", marker=dict(size=13, color="#dc3c3d", symbol="star"),
                        hovertemplate=f"{math.ceil(n_star):,} calls<extra>break-even</extra>")
    data.style(fig, 430)
    fig.update_xaxes(type="log", title="calls", range=[0, 6], dtick=1)
    fig.update_yaxes(type="log", title="total seconds, compile included")
    st.plotly_chart(fig, key="total", alt="Total time against number of calls for the two implementations")

    st.subheader("Cold compile time of every kernel")
    t = df[(df["size_label"] == size) & df["impl"].isin([i for i in data.IMPLS if i.startswith(("numba", "docc"))])]
    wide = t.pivot(index="variant", columns="impl", values="compile_s")
    wide = wide.reindex(index=[v for v in data.VARIANTS if v in wide.index], columns=[i for i in data.IMPLS if i in wide.columns])
    st.dataframe(wide.rename(index=data.label, columns=data.impl_label).map(lambda s: "–" if np.isnan(s) else f"{s:.2f} s"))
    st.caption("First call in a fresh process minus a warm call. It includes each compiler's own start-up, which a long-lived process pays once.")
