"""Figures for the README, drawn only from files in results/.

Two rules shape them. A speedup is a ratio, so it goes on a log axis as a point with its interval, never as
a bar. And a kernel that DOCC compiled to a wrong answer gets words where its point would be: no figure may
show a speed for an incorrect result.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from .config import IMPL_LABELS, IMPLS, SIZE_ORDER  # noqa: E402
from .kernels import VARIANT_LABELS, VARIANTS  # noqa: E402

INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
CRITICAL, NEUTRAL = "#dc3c3d", "#f0f0f0"

# One look per implementation, everywhere. Shape repeats what colour says.
LOOK = {
    "docc_seq": dict(color=BLUE, marker="o"),
    "docc_none": dict(color=BLUE, marker="P"),
    "docc_seq_nonorm": dict(color=BLUE, marker="*"),
    "docc_seq_strict": dict(color=BLUE, marker="X"),
    "docc_omp": dict(color=BLUE, marker="o"),
    "numba": dict(color=GREY, marker="s"),
    "numba_fast": dict(color=ORANGE, marker="s"),
    "numba_par": dict(color=ORANGE, marker="s"),
    "c_O3": dict(color="#b5b5b5", marker="D"),
    "c_O3_fast": dict(color=AQUA, marker="D"),
    "c_O3_omp": dict(color=AQUA, marker="D"),
    "numpy": dict(color="#5b5b5b", marker="^"),
    "python": dict(color="#b5b5b5", marker="v"),
}
UNIT = {"hawkes": ("event", 1), "hawkes_multi": ("event", 1), "ba": ("observation", 1),
        "stencil": ("cell update", 50), "matmul": ("multiply-add", 1), "fir": ("multiply-add", 8 * 64)}
FAMILY_LABELS = {"hawkes": "Hawkes likelihood", "hawkes_multi": "Hawkes, 4 scales + gradient",
                 "ba": "Bundle adjustment", "stencil": "2-D stencil", "matmul": "Matrix multiply", "fir": "FIR filter bank"}


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 12, "xtick.labelsize": 9, "ytick.labelsize": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "savefig.dpi": 180,
        "xtick.major.width": 0.8, "ytick.major.width": 0, "xtick.minor.width": 0,
    })


def _title(fig, title: str, subtitle: str = "", x: float = 0.012):
    """A finding, then what is plotted. Placed in inches so it sits the same on every figure."""
    h = fig.get_figheight()
    fig.text(x, 1 - 0.16 / h, title, fontsize=13, fontweight="semibold", va="top", ha="left")
    if subtitle:
        fig.text(x, 1 - 0.44 / h, subtitle, fontsize=9.5, color=INK_2, va="top", ha="left", linespacing=1.35)


def _ratio_axis(ax, lo: float, hi: float):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.grid(axis="x", color=GRID, linewidth=0.8)


def _rows(ax, labels: list[str]):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def _ordered(variants) -> list[str]:
    """Registry order, with each adapted variant directly below the original it replaces."""
    out = []
    for v in VARIANTS:
        if VARIANTS[v].adapted_from is None:
            out += [v] + [a for a in VARIANTS if VARIANTS[a].adapted_from == v]
    return [v for v in out if v in set(variants)]


def _load(results: Path):
    summary = pd.read_csv(results / "summary.csv", keep_default_na=False, na_values=[""])
    speed = pd.read_csv(results / "speedups.csv")
    head = json.loads((results / "headline.json").read_text())
    return summary, speed, head


# ---------------------------------------------------------------------------
def headline_speedup(results: Path, out: Path) -> Path:
    """Single-thread speed relative to Numba fastmath, one row per kernel variant."""
    summary, speed, head = _load(results)
    size = head["size"]
    s = speed[(speed["baseline"] == "numba_fast") & (speed["size_label"] == size) & (speed["threads"] == 1)]
    status = summary[(summary["impl"] == "docc_seq") & (summary["size_label"] == size) & (summary["threads"] == 1)]
    status = status.set_index("variant")["status"]
    order = _ordered(status.index)
    series = [("numpy", "NumPy / SciPy"), ("numba", "Numba, default"), ("c_O3_fast", "C, gcc -O3 -ffast-math"),
              ("docc_seq", f"DOCC {head['docc_version']}, sequential")]
    values = s[s["impl"].isin([i for i, _ in series])]
    lo = min(0.5, values["ci_low"].min()) * 0.75
    hi = max(2.0, values["ci_high"].max()) * 1.35

    fig, ax = plt.subplots(figsize=(8.4, 1.75 + 0.4 * len(order)))
    fig.subplots_adjust(left=0.335, right=0.985, top=1 - 1.18 / fig.get_figheight(), bottom=0.52 / fig.get_figheight())
    _rows(ax, [VARIANT_LABELS[v] for v in order])
    _ratio_axis(ax, lo, hi)
    ax.axvline(1, color=INK_2, linewidth=1.2, zorder=1)
    nudge = {"numba": -0.2, "c_O3_fast": 0.2}               # neighbours that would sit on top of each other
    for impl, label in series:
        rows = s[s["impl"] == impl].set_index("variant")
        focal = impl == "docc_seq"
        ys, xs = [], []
        for row, v in enumerate(order):
            y = row + nudge.get(impl, 0)
            if v in rows.index and status[v] == "ok":
                r = rows.loc[v]
                ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=LOOK[impl]["color"], linewidth=2.2 if focal else 1.4,
                        solid_capstyle="round", zorder=4 if focal else 2)
                xs.append(r["speedup"])
                ys.append(y)
        ax.scatter(xs, ys, s=72 if focal else 40, color=LOOK[impl]["color"], marker=LOOK[impl]["marker"],
                   edgecolor=SURFACE, linewidth=1.0, zorder=5 if focal else 3, label=label)
    for y, v in enumerate(order):
        if status[v] != "ok":
            ax.text(0.5, y, "✗  DOCC's answer is wrong, so there is no speed to show", color=CRITICAL, fontsize=9.2, va="center", ha="center",
                    transform=ax.get_yaxis_transform(), fontfamily=["Inter", "DejaVu Sans"],
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2.5), zorder=6)
    ax.set_xlabel("Speed relative to Numba with fastmath (log scale; right is faster)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0.004, 1 - 0.83 / fig.get_figheight()),
               ncols=4, handletextpad=0.1, columnspacing=1.4, borderpad=0)
    vs = head["speedup_docc_seq_vs"]["numba_fast"]
    n_bad = sum(status[v] != "ok" for v in order)
    _title(fig, f"DOCC keeps pace with Numba on most kernels, and gets {n_bad} of {head['n_variants']} wrong"
           if 0.75 <= vs["geomean"] <= 1.33 else f"DOCC against Numba, kernel by kernel ({n_bad} of {head['n_variants']} wrong)",
           f"One thread, size {size}. Bars: 95% bootstrap intervals (often narrower than the marker). Adapted rows avoid the bug by hand.")
    path = out / "headline_speedup_vs_numba.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def runtime_vs_size(results: Path, out: Path) -> list[Path]:
    """Time per unit of work against problem size: flat means linear scaling, a rise at the left is call overhead."""
    summary, _, _ = _load(results)
    ok = summary[summary["verified"].astype(str).str.lower().eq("true") & (summary["threads"] == 1) & ~summary["size_label"].isin(["ladybug", "Mminus"])]
    show = {"hawkes": "hawkes_indexed", "hawkes_multi": "hawkes_multi_adapt1", "ba": "ba_residual_jacobian",
            "stencil": "stencil_loop", "matmul": "matmul_loop", "fir": "fir_bank"}
    impls = ["numpy", "numba", "numba_fast", "c_O3_fast", "docc_none", "docc_seq"]

    def work(kernel, n):
        ops = {"stencil": (n - 2) ** 2, "matmul": n**3, "fir": n}.get(kernel, n)
        return ops * UNIT[kernel][1]

    def draw(ax, kernel, small):
        variant = show[kernel]
        for impl in impls:
            name = variant
            rows = ok[(ok["variant"] == name) & (ok["impl"] == impl)]
            if rows.empty and VARIANTS[name].adapted_from:
                rows = ok[(ok["variant"] == VARIANTS[name].adapted_from) & (ok["impl"] == impl)]
            if rows.empty:
                continue
            rows = rows.sort_values("n")
            y = [1e9 * t / work(kernel, n) for t, n in zip(rows["median_s"], rows["n"])]
            focal = impl == "docc_seq"
            ax.plot(rows["n"], y, color=LOOK[impl]["color"], marker=LOOK[impl]["marker"], markersize=6.5 if focal else 5,
                    linewidth=2.2 if focal else 1.4, markeredgecolor=SURFACE, markeredgewidth=0.8,
                    linestyle="--" if impl == "docc_none" else "-", zorder=5 if focal else 3, label=IMPL_LABELS[impl])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ns = sorted(ok.loc[ok["variant"] == variant, "n"].unique())
        ax.xaxis.set_major_locator(FixedLocator(ns))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e4 else f"{v:g}"))
        lo, hi = ax.get_ylim()
        for steps in ((1, 2, 5), (1, 1.5, 2, 3, 4, 5, 7), (1, 1.2, 1.4, 1.6, 1.8, 2, 2.2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 9)):
            ticks = [m * 10.0**e for e in range(-3, 5) for m in steps if lo <= m * 10.0**e <= hi]
            if len(ticks) >= 4:
                break
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.margins(x=0.08)
        ax.set_title(FAMILY_LABELS[kernel], fontsize=10.5, pad=6)
        ax.set_ylabel(f"ns per {UNIT[kernel][0]}", fontsize=9)
        ax.tick_params(axis="y", labelsize=9)
        ax.set_xlabel({"stencil": "grid side N", "matmul": "matrix side N", "ba": "observations", "fir": "samples"}.get(kernel, "events"), fontsize=9)

    kernels = [k for k in show if (ok["variant"] == show[k]).any()]
    paths = []
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 6.3))
    for ax, k in zip(axes.flat, kernels):
        draw(ax, k, True)
    for ax in axes.flat[len(kernels):]:
        ax.set_visible(False)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.075, hspace=0.42, wspace=0.34)
    seen = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    order = [IMPL_LABELS[i] for i in reversed(impls) if IMPL_LABELS[i] in seen]
    fig.legend([seen[x] for x in order], order, loc="upper left", bbox_to_anchor=(0.004, 0.915), ncols=6, columnspacing=1.3, handletextpad=0.5)
    _title(fig, "Cost per unit of work, by problem size", "One thread, medians, log-log; lower is faster. A line that rises to the left is paying a fixed cost per call.")
    path = out / "runtime_vs_size.png"
    fig.savefig(path)
    plt.close(fig)
    paths.append(path)
    for k in kernels:
        fig, ax = plt.subplots(figsize=(5.2, 3.9))
        draw(ax, k, False)
        ax.set_title("")
        fig.subplots_adjust(left=0.125, right=0.975, top=0.80, bottom=0.125)
        ax.legend(loc="upper left", bbox_to_anchor=(-0.13, 1.14), ncols=3, fontsize=8, columnspacing=1.2, handletextpad=0.5)
        _title(fig, FAMILY_LABELS[k], x=0.02)
        path = out / f"runtime_vs_size_{k}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def compile_cost(results: Path, out: Path) -> Path:
    summary, _, head = _load(results)
    size = head["size"]
    d = summary[(summary["size_label"] == size) & (summary["threads"] == 1)]
    order = _ordered(d.loc[(d["impl"] == "docc_seq") & d["compile_s"].notna(), "variant"])
    series = [("c_O3", "C, gcc -O3 (ahead of time)", "build_s"), ("numba", "Numba", "compile_s"), ("docc_seq", "DOCC sequential", "compile_s")]
    fig, ax = plt.subplots(figsize=(8.4, 1.6 + 0.33 * len(order)))
    fig.subplots_adjust(left=0.335, right=0.975, top=1 - 1.12 / fig.get_figheight(), bottom=0.5 / fig.get_figheight())
    _rows(ax, [VARIANT_LABELS[v] for v in order])
    top = 0
    for impl, label, col in series:
        rows = d[d["impl"] == impl].set_index("variant")[col]
        xs = [rows.get(v, np.nan) for v in order]
        top = max(top, np.nanmax(xs))
        ax.scatter(xs, range(len(order)), s=60 if impl == "docc_seq" else 40, color=LOOK[impl]["color"], marker=LOOK[impl]["marker"],
                   edgecolor=SURFACE, linewidth=1.0, zorder=3, label=label)
    ax.set_xlim(0, top * 1.06)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Seconds")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="upper left", bbox_to_anchor=(0.004, 1 - 0.78 / fig.get_figheight()), ncols=3, handletextpad=0.1, columnspacing=1.4, borderpad=0)
    _title(fig, "What the first call costs", "Cold compile time in a fresh process: first call minus a warm call, median over rounds. Includes each JIT's own start-up.")
    path = out / "compile_cost.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def scaling_threads(results: Path, out: Path) -> Path | None:
    scaling = pd.read_csv(results / "scaling.csv")
    if scaling.empty:
        return None
    n = int(scaling["threads"].max())
    sizes = [s for s in reversed(SIZE_ORDER) if s in set(scaling["size_label"]) and s != "ladybug"]
    largest = {v: next(s for s in sizes if ((scaling["variant"] == v) & (scaling["size_label"] == s)).any()) for v in scaling["variant"].unique() if ((scaling["variant"] == v) & (scaling["size_label"] != "ladybug")).any()}
    order = [v for v in VARIANTS if v in largest and VARIANTS[v].parallel_safe and v != "matmul_at"]
    series = [("c_O3_omp", "C + OpenMP"), ("numba_par", "Numba prange"), ("docc_omp", "DOCC openmp")]
    fig, ax = plt.subplots(figsize=(8.4, 1.7 + 0.42 * len(order)))
    fig.subplots_adjust(left=0.27, right=0.975, top=1 - 1.12 / fig.get_figheight(), bottom=0.5 / fig.get_figheight())
    _rows(ax, [f"{VARIANT_LABELS[v]} ({largest[v]})" for v in order])
    for ref, text in ((1, "no gain"), (n, "ideal")):
        ax.axvline(ref, color=INK_2 if ref == n else AXIS, linewidth=1.2, linestyle=(0, (5, 3)) if ref == n else "-", zorder=1)
        ax.text(ref, -0.72, text, fontsize=8.5, color=INK_2, ha="center", va="bottom")
    for impl, label in series:
        rows = scaling[scaling["impl"] == impl].set_index(["variant", "size_label"])["scaling"]
        xs = [rows.get((v, largest[v]), np.nan) for v in order]
        ax.scatter(xs, range(len(order)), s=66 if impl == "docc_omp" else 46, color=LOOK[impl]["color"], marker=LOOK[impl]["marker"],
                   edgecolor=SURFACE, linewidth=1.0, zorder=3, label=label)
    ax.set_xlim(0, max(n * 1.12, scaling["scaling"].max() * 1.05 if len(order) else n))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel(f"Speedup from 1 to {n} threads")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="upper left", bbox_to_anchor=(0.004, 1 - 0.78 / fig.get_figheight()), ncols=3, handletextpad=0.1, columnspacing=1.4, borderpad=0)
    _title(fig, f"Going from 1 to {n} threads", "Each implementation against itself, at the largest size measured. This says nothing about which one is fastest.")
    path = out / "scaling_threads.png"
    fig.savefig(path)
    plt.close(fig)
    return path


PALE_GREEN, DARK_GREEN = "#dcf2df", "#006c10"
SYMBOL = {"ok": ("✓", PALE_GREEN, DARK_GREEN), "incorrect": ("✗", CRITICAL, "white"), "crashed": ("!", CRITICAL, "white"),
          "compile_error": ("E", "#fbb315", "#0b0b0b"), "timeout": ("T", "#fbb315", "#0b0b0b"), "unavailable": ("?", NEUTRAL, INK_2),
          "n/a": ("–", NEUTRAL, INK_2)}


def correctness_matrix(results: Path, out: Path) -> Path:
    m = pd.read_csv(results / "correctness_matrix.csv", index_col=0, keep_default_na=False)
    cols, rows = [c for c in IMPLS if c in m.columns], _ordered(m.index)
    fig, ax = plt.subplots(figsize=(8.4, 1.95 + 0.33 * len(rows)))
    fig.subplots_adjust(left=0.335, right=0.905, top=1 - 1.82 / fig.get_figheight(), bottom=0.1 / fig.get_figheight())
    for y, v in enumerate(rows):
        for x, c in enumerate(cols):
            mark, fill, ink = SYMBOL.get(m.loc[v, c] or "n/a", ("–", NEUTRAL, INK_2))
            ax.add_patch(plt.Rectangle((x - 0.47, y - 0.44), 0.94, 0.88, facecolor=fill, linewidth=0))
            ax.text(x, y, mark, ha="center", va="center", color=ink, fontsize=11, fontfamily="DejaVu Sans")
    ax.set_xlim(-0.5, len(cols) - 0.5)
    _rows(ax, [VARIANT_LABELS[v] for v in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(cols)), [IMPL_LABELS[c] for c in cols], rotation=38, ha="left", fontsize=9, color=INK)
    ax.tick_params(axis="x", length=0, pad=1)
    for side in ax.spines.values():
        side.set_visible(False)
    used = [s for s in SYMBOL if s in set(m.values.ravel())]
    words = {"ok": "correct", "incorrect": "wrong result", "n/a": "does not apply", "crashed": "crashed", "compile_error": "did not compile",
             "timeout": "timed out", "unavailable": "not installed"}
    _title(fig, "Who gets the right answer", "Worst outcome over every size, thread count and round.   " + "   ".join(f"{SYMBOL[s][0]}  {words[s]}" for s in used))
    fig.texts[-1].set_fontfamily(["Inter", "DejaVu Sans"])
    path = out / "correctness_matrix.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(results: Path, out: Path) -> list[Path]:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    made = [headline_speedup(results, out), *runtime_vs_size(results, out), compile_cost(results, out),
            scaling_threads(results, out), correctness_matrix(results, out)]
    return [p for p in made if p]
