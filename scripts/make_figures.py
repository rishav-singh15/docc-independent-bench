"""Draw the figures and refresh the generated blocks in the documents.

    python scripts/make_figures.py --all            figures only
    python scripts/make_figures.py --all --docs     and every <!-- NAME:START --> ... <!-- NAME:END --> block

Measured numbers live inside those blocks, so they can only come from results/. tests/test_docs.py checks that
the blocks are up to date.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from dbench.analysis import describe_run  # noqa: E402
from dbench.config import IMPL_LABELS, SIZES  # noqa: E402
from dbench.kernels import VARIANT_LABELS, VARIANTS  # noqa: E402


def digits(x: float, n: int = 3) -> str:
    """n significant digits, trailing zeros kept, no exponents: 4.70, 43.5, 2,960."""
    if not x:
        return "0"
    x = float(f"{x:.{n - 1}e}")
    return f"{x:,.{max(0, n - 1 - math.floor(math.log10(abs(x))))}f}"


def ms(x) -> str:
    return "–" if pd.isna(x) else digits(x * 1e3)


def ratio(x) -> str:
    return "–" if pd.isna(x) else f"{x:.2f}×"


def table(header: list[str], rows: list[list[str]], left: int = 1) -> str:
    align = ["---"] * left + ["---:"] * (len(header) - left)
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [header, align, *rows])


def ordered(variants) -> list[str]:
    out = []
    for v in VARIANTS:
        if VARIANTS[v].adapted_from is None:
            out += [v] + [a for a in VARIANTS if VARIANTS[a].adapted_from == v]
    return [v for v in out if v in set(variants)]


class Results:
    def __init__(self, folder: Path):
        self.summary = pd.read_csv(folder / "summary.csv", keep_default_na=False, na_values=[""])
        self.summary["verified"] = self.summary["verified"].astype(str).str.lower().eq("true")
        self.speed = pd.read_csv(folder / "speedups.csv")
        self.even = pd.read_csv(folder / "break_even.csv")
        self.scaling = pd.read_csv(folder / "scaling.csv")
        self.head = json.loads((folder / "headline.json").read_text())
        self.env = json.loads((folder / "env.json").read_text())
        self.manifest = json.loads((folder / "run_manifest.json").read_text())
        self.extras, self.repros, self.versions = (
            json.loads(p.read_text()) if p.exists() else {} for p in (folder / f"{n}.json" for n in ("extras", "repros", "speed_by_version")))
        self.size = self.head["size"]

    def cell(self, variant, impl, col, size=None, threads=1, verified=True):
        s = self.summary
        s = s[(s["variant"] == variant) & (s["impl"] == impl) & (s["size_label"] == (size or self.size)) & (s["threads"] == threads)]
        if s.empty and VARIANTS[variant].adapted_from and impl.startswith("c_"):
            return self.cell(VARIANTS[variant].adapted_from, impl, col, size, threads, verified)
        return float("nan") if s.empty or (verified and not s.iloc[0]["verified"]) else s.iloc[0][col]

    def speedup(self, variant, impl, baseline):
        s = self.speed
        s = s[(s["variant"] == variant) & (s["impl"] == impl) & (s["baseline"] == baseline) & (s["size_label"] == self.size) & (s["threads"] == 1)]
        return None if s.empty else s.iloc[0]


def block_headline(r: Results) -> str:
    return f"**Headline:** {r.head['text']}"


def block_runtimes(r: Results) -> str:
    impls = ["numpy", "numba", "numba_fast", "c_O3_fast", "docc_none", "docc_seq"]
    names = ordered(r.summary["variant"])
    rows = []
    for v in names:
        cells = [ms(r.cell(v, i, "median_s")) for i in impls]
        status = r.cell(v, "docc_seq", "status", verified=False)
        if status == "incorrect":
            cells[-2] = cells[-1] = "✗\u00a0wrong"
            vs = "–"
        else:
            s = r.speedup(v, "docc_seq", "numba_fast")
            vs = "–" if s is None else f"**{s['speedup']:.2f}×** [{s['ci_low']:.2f},\u00a0{s['ci_high']:.2f}]"
        rows.append([VARIANT_LABELS[v], *cells, vs])
    header = ["Kernel", *(IMPL_LABELS[i] for i in impls), "DOCC sequential vs Numba fastmath"]
    n = {k: SIZES[k][r.size] for k in SIZES}
    return (f"Milliseconds, one thread, size {r.size}: {n['hawkes']:,} events or observations, a grid of {n['stencil']} × {n['stencil']}, matrices of {n['matmul']} × {n['matmul']}, "
            f"{n['fir']:,} samples. The last column is a speedup with its 95% interval; above 1 means DOCC is faster.\n\n" + table(header, rows))


def block_geomeans(r: Results) -> str:
    names = {"numba_fast": "Numba fastmath (like for like)", "numba": "Numba, default", "c_O3_fast": "C, `-O3 -ffast-math`", "c_O3": "C, `-O3`", "numpy": "NumPy / SciPy"}
    rows = []
    for base, label in names.items():
        s = r.head["speedup_docc_seq_vs"].get(base)
        if s:
            rows.append([label, ratio(s["geomean"]), s["n_kernels"], s["faster_on"], s["slower_on"],
                         f"{s['best']['speedup']:.2f}× ({VARIANT_LABELS[s['best']['variant']]})", f"{s['worst']['speedup']:.2f}× ({VARIANT_LABELS[s['worst']['variant']]})"])
    return table(["DOCC sequential against", "Geometric mean", "Kernels", "Faster on", "Slower on", "Best", "Worst"], rows)


def block_compile(r: Results) -> str:
    rows = []
    for v in ordered(r.summary["variant"]):
        docc = r.cell(v, "docc_seq", "compile_s", verified=False)
        even = r.even[(r.even["variant"] == v) & (r.even["impl"] == "docc_seq") & (r.even["size_label"] == r.size) & (r.even["baseline"] == "numpy")]
        calls = "–" if even.empty else ("never" if even.iloc[0]["break_even_calls"] == float("inf") else f"{max(1, math.ceil(even.iloc[0]['break_even_calls'])):,}")
        rows.append([VARIANT_LABELS[v], *(f"{x:.2f}" if pd.notna(x) else "–" for x in
                    (r.cell(v, "c_O3", "build_s"), r.cell(v, "numba", "compile_s"), r.cell(v, "numba_fast", "compile_s"), docc)), calls])
    return table(["Kernel", "gcc -O3 (s)", "Numba (s)", "Numba fastmath (s)", "DOCC sequential (s)", "DOCC calls to beat NumPy"], rows)


def block_overhead(r: Results) -> str:
    o = r.extras.get("call_overhead_us")
    if not o:
        return "_Run `make extras`._"
    names = {"numba": "Numba", "c_ctypes": "C through ctypes", "docc_compiled_handle": "DOCC, handle from `f.compile(...)`", "docc_decorated": "DOCC, calling the decorated function"}
    return table(["Entering a compiled kernel", "Microseconds per call"], [[label, digits(o[k], 2)] for k, label in names.items()])


def block_scaling(r: Results) -> str:
    if r.scaling.empty:
        return "_Single-threaded run only._"
    n = int(r.scaling["threads"].max())
    rows = []
    for v in ordered(r.scaling["variant"]):
        if not VARIANTS[v].parallel_safe:
            continue
        d = r.scaling[(r.scaling["variant"] == v) & (r.scaling["size_label"] != "ladybug")]
        size = next((s for s in ("L", "M", "S") if s in set(d["size_label"])), None)
        d = d[d["size_label"] == size].set_index("impl")
        cells = [f"{d.loc[i, 'scaling']:.2f}× ({ms(d.loc[i, 'tn_s'])})" if i in d.index else "–" for i in ("numba_par", "docc_omp", "c_O3_omp")]
        if any(c != "–" for c in cells):
            rows.append([f"{VARIANT_LABELS[v]} ({size})", *cells])
    omp, seq = (r.cell("stencil_slices", i, "median_s") for i in ("docc_omp", "docc_seq"))
    return f"Speedup from 1 to {n} threads, with the {n}-thread time in milliseconds.\n\n" + table(["Kernel (size)", "Numba parallel", "DOCC openmp", "C OpenMP"], rows) + f"""

Each number compares an implementation with itself, so a good one can hide a slow start. Three of DOCC's rows need a word of explanation. The stencil with loops is not made
parallel at all. The stencil with slices scales well, but from a poor start: on one thread, `openmp` needs {ms(omp)} ms at size {r.size} where `sequential` needs {ms(seq)} ms
([issue 9](ISSUES_FOUND.md#issue-9-the-openmp-target-pays-a-division-for-every-element)). And the loop matmul gains more than two threads can give only because its loop order is so bad for the
cache ([issue 8](ISSUES_FOUND.md#issue-8-normalisation-picks-the-worst-loop-order-for-matrix-multiplication))."""


def block_normalize(r: Results) -> str:
    rows = []
    for v in ordered(r.summary["variant"]):
        a, b = r.cell(v, "docc_seq", "median_s"), r.cell(v, "docc_seq_nonorm", "median_s")
        if pd.notna(a) and pd.notna(b):
            rows.append([VARIANT_LABELS[v], ms(a), ms(b), f"{a / b:.2f}×"])
    return table(["Kernel", "DOCC sequential (ms)", "with `normalize=False` (ms)", "Speedup from turning it off"], rows)


def block_precision(r: Results) -> str:
    rows = []
    for v in ("hawkes_multi_adapt1", "ba_residual_jacobian"):
        cells = []
        for impl in ("numba", "numba_fast", "c_O3_fast", "docc_seq", "docc_seq_strict"):
            s = r.summary[(r.summary["variant"].isin([v, VARIANTS[v].adapted_from or v] if impl.startswith("c_") else [v])) & (r.summary["impl"] == impl) & r.summary["verified"]]
            cells.append("–" if s.empty else f"{s['max_rel_err'].max():.1e}")
        rows.append([VARIANT_LABELS[v], *cells])
    wrong = r.summary.loc[r.summary["status"] == "incorrect", "max_rel_err"].min()
    return table(["Largest relative error", "Numba", "Numba fastmath", "C -ffast-math", "DOCC sequential", "DOCC, no FMA"], rows) + f"""

All of this is rounding. The tolerance is 1e-7, and the smallest error among the wrong results is {wrong:.0%}, so nothing here is a close call. Switching off fused multiply-adds
(`fp_contract=False`) makes no difference at this level."""


def block_env(r: Results) -> str:
    e, p = r.env, r.env["packages"]
    rows = [["CPU", f"{e['cpu_model']}, {e['cores']} cores, virtual machine ({e['virtualised']})"], ["Vector units", "AVX-512" if e["avx512"] else "AVX2" if e["avx2"] else "no AVX2"],
            ["Memory", f"{e['ram_gib']} GiB"], ["System", f"{e['os']}, Linux {e['kernel']}"], ["Python", f"{e['python']}, NumPy {p['numpy']}, SciPy {p['scipy']}"],
            ["DOCC", f"docc-compiler {p['docc-compiler']}, remote tuning off"], ["DOCC's compiler", f"{e['docc_backend_compiler_version'].split(' (')[0]}, OpenMP runtime `{Path(e['openmp_runtime']).name}`"],
            ["Numba", f"{p['numba']} (llvmlite {p['llvmlite']})"], ["C compiler", e["gcc"]],
            ["Run", describe_run(r.manifest)]]
    return table(["", ""], rows, left=2)


def block_issues(r: Results) -> str:
    """The table of ISSUES_FOUND.md with its links pointed at that file."""
    text = (ROOT / "ISSUES_FOUND.md").read_text()
    summary = text[text.index("| | What happens") :].split("\n\n")[0]
    return summary.replace("](#", "](ISSUES_FOUND.md#")


def repro_times(r: Results, script: str) -> tuple[list[str], dict[str, dict[str, float]]]:
    """The timing lines a repro printed: {version: {case: milliseconds}}."""
    out = {}
    for label, record in r.repros.items():
        lines = record["results"].get(script, {}).get("output", [])
        found = dict(m.groups() for m in (re.match(r"N=\d+\s+(.+?)\s{2,}([\d.]+) ms", line) for line in lines) if m)
        if found:
            out[label] = {case: float(value) for case, value in found.items()}
    return list(out), out


def version_table(r: Results, script: str, cases: dict[str, str]) -> str:
    labels, times = repro_times(r, script)
    return table(["Milliseconds", *(label.replace("docc-compiler ", "").replace("main @ ab87b0c (2026-12-23)", "`main`") for label in labels)],
                 [[name, *(digits(times[label][case]) for label in labels)] for case, name in cases.items()])


def block_issue8(r: Results) -> str:
    return version_table(r, "issue_08_matmul_loop_order",
                         {"none": '`target="none"`', "sequential": '`target="sequential"`', "sequential, normalize=False": '`target="sequential", normalize=False`'})


def block_issue9(r: Results) -> str:
    return version_table(r, "issue_09_openmp_collapse", {"sequential": '`target="sequential"`, one thread', "openmp": '`target="openmp"`, two threads'})


def block_main_speed(r: Results) -> str:
    old, new = r.versions.values()
    shown = [("fir_bank", "M"), ("stencil_loop", "Mminus"), ("stencil_slices", "Mminus"), ("stencil_loop", "M"), ("stencil_slices", "M")]
    rows, rest = [], []
    for size in new:
        for v, b in new[size].items():
            a = old[size][v]
            if a["status"] == b["status"] == "ok" and (v, size) not in shown:
                rest.append(b["median_s"] / a["median_s"])
    for v, size in shown:
        a, b = old[size][v]["median_s"], new[size][v]["median_s"]
        side = f", {SIZES['stencil'][size]} × {SIZES['stencil'][size]}" if v.startswith("stencil") else ""
        rows.append([VARIANT_LABELS[v] + side, ms(a), ms(b), f"{b / a:.1f}×"])
    return table(["`sequential`, one thread (ms)", "0.9.0", "`main`", "Time on `main`"], rows) + \
        f"\n\nEverything else that both versions get right takes {min(rest):.2f} to {max(rest):.2f} times as long on `main`."


def block_ablation(r: Results) -> str:
    """One change at a time in the C++ that DOCC generates, from repro/main_vectorisation.py."""
    found = {}
    for label, record in r.repros.items():
        lines = record["results"].get("main_vectorisation", {}).get("output", [])
        kernel = None
        for line in lines:
            m = re.match(r"  (.+?)\s{2,}([\d.]+) us", line)
            if m:
                found[label, kernel, m[1]] = float(m[2])
            elif not line.startswith(" "):
                kernel = line.strip()
    old, new = list(dict.fromkeys(k[0] for k in found))[:2]
    edits = {"as generated": None, "a * b + c instead of fma(a, b, c)": None, "without vectorize(disable)": None}
    names = {"row_dots": "Dot products of rows", "smooth": "Stencil", "square": "Matrix product, `i-k-j`"}

    def cell(*key):
        return digits(found[key]) if key in found else "no such call"

    return table(["250 × 250, in cache, one thread, fastest of 40 samples (µs)", "0.9.0", "`main`", "`main` with `a * b + c`", "`main` without `vectorize(disable)`"],
                 [[name, cell(old, k, "as generated"), *(cell(new, k, e) for e in edits)] for k, name in names.items()])


def block_power(r: Results) -> str:
    impls = ["numba_fast", "c_O3_fast", "docc_none", "docc_seq"]
    rows = []
    for v in ("stencil_loop", "stencil_slices", "matmul_loop"):
        sizes = SIZES[VARIANTS[v].kernel]
        pairs = [(r.cell(v, i, "median_s", size="Mminus"), r.cell(v, i, "median_s", size="M")) for i in impls]
        rows.append([f"{VARIANT_LABELS[v]}, side {sizes['Mminus']} → {sizes['M']}", *("–" if pd.isna(a) else f"{ms(a)} → {ms(b)}" for a, b in pairs)])
    g = r.head["speedup_docc_seq_vs"]["numba_fast"]

    def fall(impl):
        return " to ".join(ms(r.cell("stencil_loop", impl, "median_s", size=s)) for s in ("M", "Mminus")) + " ms"

    return table(["Milliseconds, one thread", *(IMPL_LABELS[i] for i in impls)], rows) + f"""

The stencil has 5% less to do, and the product 7%. The time falls by far more: for C from {fall('c_O3_fast')}, for DOCC's default target from {fall('docc_none')}.
On this processor, two arrays that lie a whole number of mebibytes apart get in each other's way. A grid of 1024 × 1024 doubles fills exactly 8 MiB, and
NumPy puts the next one right behind it. (The lab notes tell [how this was found](docs/NOTES.md#the-wrong-culprit), after first blaming something else.)
The loop matmul has a more ordinary problem: steps of 4096 bytes down a column keep landing in the same few places of the cache.

Two conclusions survive the change and one does not. Slices are still DOCC's best case, and the loop matmul is still its worst. But DOCC's lead on the plain
stencil exists only at 1024, where its wide vectors suffer less from the collision. At 1000 the loop waits for memory, whoever compiled it.
With the smaller sizes, the average against Numba with fastmath is {g['geomean_off_powers_of_two']:.2f}× instead of {g['geomean']:.2f}×."""


def block_options(r: Results) -> str:
    o = r.extras.get("options")
    if not o:
        return "_Run `make extras`._"
    return table(["Loop matmul, ms", "All three in one script", "One process each"],
                 [[f"`{name}`" if name == "none" else name.replace("sequential", "`sequential`").replace("normalize=False", "`normalize=False`"),
                   digits(o["one_script"][name]), digits(o["one_process_each"][name])] for name in o["one_script"]])


def block_noise(r: Results) -> str:
    n = r.head["noise"]
    return (f"Of the {n['processes']:,} one-thread measurements at size {r.size}, {n['slow_share']:.0%} took more than one and a half times as long as the fastest of their kind. "
            f"In the worst round it was {n['slow_share_worst_round']:.0%}.")


def block_distance(r: Results) -> str:
    d = r.extras.get("array_distance")
    if not d:
        return "_Run `make extras`._"

    def words(gap):
        big = gap - 16
        return f"{gap} bytes" if gap < 4096 else f"{big // 1024} KiB and 16 bytes" if big < 2**20 else f"{big // 2**20} MiB and 16 bytes"

    return table(["Gap between the two arrays", "`none` (ms)", "`sequential` (ms)", "`none`, huge pages off (ms)"],
                 [[words(x["gap_bytes"]), *(digits(x[k], 2) for k in ("none_ms", "sequential_ms", "none_without_huge_pages_ms"))] for x in d])


def block_fir(r: Results) -> str:
    f = r.extras.get("fir")
    if not f:
        return "_Run `make extras`._"
    g = r.extras["fir_gathers"]
    return table(["FIR bank, one thread, size M", "ms"], [[name, digits(value)] for name, value in f.items()]) + f"""

Two things stand out. The same C runs much faster through clang than through gcc, so part of DOCC's lead over the C baseline is simply clang. And Numba catches up once its index is
unsigned. In Python `x[-1]` means the last element, so Numba has to test every index for a negative value. It still vectorises the loop, but it can no longer load eight neighbours of `x` at once. It
has to collect them with gather instructions, which are slow: the machine code contains {g['Numba fastmath']} of them, and {g['Numba fastmath, unsigned index'] or 'none'} once the index is unsigned."""


def block_reading(r: Results) -> str:
    """What the runtime table says, in words. If a new run changes the picture, the words need a new look too."""
    def t(variant, impl):
        return ms(r.cell(variant, impl, "median_s"))

    g, f = r.head["speedup_docc_seq_vs"]["numba_fast"], r.extras["fir"]
    return f"""**The average hides the story.** Against Numba with fastmath it is {g['geomean']:.2f}×, made of values from {g['worst']['speedup']:.2f}× to {g['best']['speedup']:.2f}×.
Three things explain most of that spread:

- **Array slices are DOCC's best case.** It compiles `B[1:-1, 1:-1] = 0.25 * (A[:-2, 1:-1] + …)` into one loop without temporary arrays, so the
  stencil costs about the same written with slices ({t('stencil_slices', 'docc_seq')} ms) as with loops ({t('stencil_loop', 'docc_seq')} ms). Numba with fastmath needs {t('stencil_slices', 'numba_fast')} ms and {t('stencil_loop', 'numba_fast')} ms.
- **The lead on the FIR bank has two ordinary causes.** Numba tests every index for a negative value, because Python allows `x[-1]`. Tell it that the
  index is unsigned, and its time falls from {f['Numba fastmath']:.0f} to {f['Numba fastmath, unsigned index']:.0f} ms, next to {f['DOCC sequential']:.0f} ms for DOCC. And the C baseline goes through gcc: the same C takes {f['gcc -O3 -ffast-math']:.0f} ms from gcc
  and {f['clang -O3 -ffast-math']:.0f} ms from clang. DOCC gives you both for free, but it gives up the negative index to do so ([issue 3](ISSUES_FOUND.md#issue-3-a-computed-negative-index-leaves-the-array)).
- **Loop matmul is DOCC's worst case.** Its normalisation stage turns a good loop order into a bad one
  ([issue 8](ISSUES_FOUND.md#issue-8-normalisation-picks-the-worst-loop-order-for-matrix-multiplication)). With that stage switched off it takes {t('matmul_loop', 'docc_seq_nonorm')} ms."""


DOCS = ["README.md", "ISSUES_FOUND.md", "docs/NOTES.md"]
BLOCKS = {"HEADLINE": block_headline, "RUNTIMES": block_runtimes, "GEOMEANS": block_geomeans, "COMPILE": block_compile, "OVERHEAD": block_overhead,
          "SCALING": block_scaling, "NORMALIZE": block_normalize, "PRECISION": block_precision, "ENV": block_env,
          "ISSUES": block_issues, "ISSUE8": block_issue8, "ISSUE9": block_issue9, "MAIN_SPEED": block_main_speed, "OPTIONS": block_options, "FIR": block_fir, "READING": block_reading, "POWER": block_power, "DISTANCE": block_distance, "NOISE": block_noise, "ABLATION": block_ablation}


def render(text: str, r: Results) -> str:
    for name, make in BLOCKS.items():
        pattern = re.compile(rf"(<!-- {name}:START -->).*?(<!-- {name}:END -->)", re.S)
        if pattern.search(text):
            body = make(r)
            # the markers need lines of their own: GitHub shows Markdown on the same line as a comment as raw text
            text = pattern.sub(lambda m: f"{m[1]}\n{body}\n{m[2]}", text)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="draw every figure")
    ap.add_argument("--docs", "--readme", action="store_true", help="refresh the generated blocks in the documents")
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    results = Path(a.results)
    if a.all:
        from dbench import FIGURES_DIR, plotting

        for p in plotting.make_all(results, FIGURES_DIR if results == ROOT / "results" else results / "figures"):
            print(p)
    if a.docs:
        for name in DOCS:
            (ROOT / name).write_text(render((ROOT / name).read_text(), Results(results)))
            print(name, "refreshed")
