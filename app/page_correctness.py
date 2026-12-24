import plotly.graph_objects as go
import streamlit as st

from . import data_access as data

LEVEL = {"n/a": 0, "unavailable": 0, "skipped_too_slow": 0, "ok": 1, "timeout": 2, "runtime_error": 2, "compile_error": 2, "crashed": 3, "incorrect": 3}
MARK = {"ok": "✓", "incorrect": "✗", "crashed": "!", "compile_error": "E", "runtime_error": "R", "timeout": "T"}


def render():
    st.title("Correctness")
    matrix = data.read_csv("correctness_matrix.csv")
    if matrix.empty:
        data.summary()
    matrix = matrix.set_index("variant")
    impls = [i for i in data.IMPLS if i in matrix.columns]
    matrix = matrix[impls].fillna("n/a")
    st.caption("The worst outcome over every size, thread count and round. A cell turns red if a single run was wrong.")

    colours = [[0, "#ececec"], [0.25, "#ececec"], [0.25, "#bfe6c5"], [0.5, "#bfe6c5"], [0.5, "#fbb315"], [0.75, "#fbb315"], [0.75, "#dc3c3d"], [1, "#dc3c3d"]]
    fig = go.Figure(go.Heatmap(
        z=[[LEVEL.get(s, 2) for s in row] for row in matrix.values], x=[data.impl_label(i) for i in impls], y=[data.label(v) for v in matrix.index],
        text=[[MARK.get(s, "–") for s in row] for row in matrix.values], texttemplate="%{text}", textfont=dict(size=15, color="#191919"),
        customdata=[[data.STATUS.get(s, s) for s in row] for row in matrix.values], hovertemplate="%{y}<br>%{x}<br><b>%{customdata}</b><extra></extra>",
        zmin=0, zmax=3.999, colorscale=colours, showscale=False, xgap=3, ygap=3))
    data.style(fig, 120 + 32 * len(matrix))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top", tickangle=-30)
    st.plotly_chart(fig, key="matrix", alt="Which implementation returned correct results on which kernel")
    st.caption("✓ correct · ✗ wrong result · ! crashed · E did not compile · T timed out · – does not apply")

    failing = [(v, i) for v in matrix.index for i in impls if LEVEL.get(matrix.loc[v, i], 0) >= 2]
    st.subheader("Look inside a failure")
    if not failing:
        st.success("Nothing failed.")
    else:
        v, i = st.selectbox("Failing cell", failing, format_func=lambda c: f"{data.label(c[0])}, {data.impl_label(c[1])}", key="cell")
        detail = data.read_csv("correctness.csv")
        detail = detail[(detail["variant"] == v) & (detail["impl"] == i)]
        shown = next((d for d in detail["error_excerpt"] if isinstance(d, str) and d), "")
        st.error(shown or data.STATUS.get(matrix.loc[v, i], ""), icon="❌")
        expected = data.read_json("docc_expectations.json")
        repro = expected.get("repro", {}).get(v)
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**The smallest program that shows it**")
            st.code(data.read_text(repro) if repro else "No reduced program for this cell.", language="python", height=520)
        with right:
            st.markdown("**The C++ that DOCC generated for the benchmark kernel**")
            st.caption("Look for `= 0.0;` on the right-hand side of a sum: that is where a loop-carried value should have been read.")
            path = data.ARTIFACTS_DIR / f"{v}__{i}.cpp"
            st.code(path.read_text() if path.exists() else "No generated code was kept.", language="cpp", height=490)

    st.subheader("How far from the reference")
    err = data.read_csv("correctness.csv")
    err = err[err["max_rel_err"].notna()]
    wide = err.groupby(["variant", "impl"])["max_rel_err"].max().unstack().reindex(index=matrix.index, columns=impls)
    st.dataframe(wide.rename(index=data.label, columns=data.impl_label).map(lambda x: "–" if x != x else "0" if x == 0 else f"{x:.1e}"))
    st.caption("Largest relative error over all sizes. Rounding stays below 1e-10; every wrong result is off by more than a factor of six.")
