import plotly.graph_objects as go
import streamlit as st

from . import data_access as data


def render():
    df = data.summary()
    st.title("Explorer")
    st.caption("Medians over rounds. Bars and whiskers show only results that passed verification; everything else is in the table with its status.")

    a, b, c = st.columns([3, 2, 2])
    variants = [v for v in data.VARIANTS if v in set(df["variant"])]
    variant = a.selectbox("Kernel", variants, format_func=data.label, key="kernel")
    d = df[df["variant"] == variant]
    sizes = [s for s in data.SIZE_ORDER if s in set(d["size_label"])]
    size = b.segmented_control("Size", sizes, default="M" if "M" in sizes else sizes[0], required=True, key="size",
                               help="Mminus is M made 2% smaller, 1000 instead of 1024 or 500 instead of 512. Powers of two are an awkward size for arrays; compare the two.")
    threads = c.segmented_control("Threads", sorted(d["threads"].unique().tolist()), default=1, required=True, key="threads")
    ran = [i for i in data.IMPLS if i in set(d.loc[d["median_s"].notna(), "impl"])]
    chosen = st.multiselect("Implementations", ran, default=[i for i in ran if i not in ("python", "docc_seq_strict", "docc_seq_nonorm")],
                            format_func=data.impl_label, key="impls")
    log = st.toggle("Log scale", value=False, key="log")

    now = d[(d["size_label"] == size) & (d["threads"] == threads) & d["impl"].isin(chosen)]
    good = now[now["verified"]].sort_values("median_s", ascending=False)
    wrong = now[~now["verified"] & now["median_s"].notna()]
    left, right = st.columns(2, gap="large")
    with left:
        n = int(now["n"].iloc[0]) if len(now) else 0
        st.subheader(f"Runtime at size {size} (n = {n:,})")
        if good.empty:
            st.info("No verified result for this selection.")
        else:
            error = dict(type="data", array=good["iqr_s"] * 500, color="#666666", thickness=1.5)
            text = [data.seconds(x) for x in good["median_s"]]
            names = [data.impl_label(i) for i in good["impl"]]
            colours = [data.COLOURS[i] for i in good["impl"]]
            hover = "%{y}: %{text}<extra></extra>"
            if log:         # bars have no meaningful length on a log axis, so use points there
                trace = go.Scatter(x=good["median_s"] * 1e3, y=names, mode="markers", error_x=error, text=text, hovertemplate=hover,
                                   marker=dict(size=13, color=colours, symbol=[data.SYMBOLS[i] for i in good["impl"]]))
            else:
                trace = go.Bar(x=good["median_s"] * 1e3, y=names, orientation="h", error_x=error, text=text, hovertemplate=hover,
                               textposition="inside", insidetextanchor="start", marker=dict(color=colours, cornerradius=4), width=0.62)
            fig = data.style(go.Figure(trace), 90 + 42 * len(good))
            fig.update_xaxes(title="milliseconds (whiskers: interquartile range)", type="log" if log else "linear")
            st.plotly_chart(fig, key="bars", alt=f"Median runtime of each implementation of {data.label(variant)}")
        if len(wrong):
            names = ", ".join(data.impl_label(i) for i in wrong["impl"])
            st.error(f"**{names}** ran, but the result is wrong, so there is no speed to show.", icon="❌")
    with right:
        st.subheader("Runtime against problem size")
        fig = go.Figure()
        for impl in chosen:
            line = d[(d["impl"] == impl) & (d["threads"] == threads) & d["verified"] & (d["size_label"] != "ladybug")].sort_values("n")
            if len(line):
                fig.add_scatter(x=line["n"], y=line["median_s"] * 1e3, mode="lines+markers", name=data.impl_label(impl),
                                line=dict(color=data.COLOURS[impl], width=2), marker=dict(size=9, symbol=data.SYMBOLS[impl]),
                                text=[data.seconds(x) for x in line["median_s"]], hovertemplate="%{text} at n = %{x:,}")
        data.style(fig, 420)
        ns = {s: int(n) for s, n in zip(d["size_label"], d["n"]) if s in ("tiny", "S", "M", "L", "real")}
        fig.update_xaxes(type="log", title="n", tickvals=list(ns.values()), ticktext=[f"{n:,}" for n in ns.values()])
        fig.update_yaxes(type="log", title="milliseconds")
        st.plotly_chart(fig, key="lines", alt=f"Runtime against problem size for {data.label(variant)}")

    st.subheader("Every row behind these charts")
    table = d.sort_values(["threads", "n"]).assign(
        Implementation=lambda x: x["impl"].map(data.impl_label), Status=lambda x: x["status"].map(data.STATUS),
        Median=lambda x: x["median_s"].map(data.seconds), IQR=lambda x: x["iqr_s"].map(data.seconds),
        Compile=lambda x: x["compile_s"].where(x["impl"].str.startswith(("numba", "docc"))).map(data.seconds),
        Noisy=lambda x: x["noisy"].map({True: "IQR over 20%", False: ""}), error_excerpt=lambda x: x["error_excerpt"].fillna(""))
    table = table.rename(columns={"size_label": "Size", "threads": "Threads", "n_repeats": "Repeats", "error_excerpt": "Detail"})
    st.dataframe(table[["Implementation", "Size", "Threads", "Status", "Median", "IQR", "Compile", "Repeats", "Noisy", "Detail"]], hide_index=True)
