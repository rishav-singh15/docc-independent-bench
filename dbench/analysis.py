"""Turn raw timings into the tables the README, the figures and the app are built from.

    python -m dbench.analysis                       # reads and writes results/
    python -m dbench.analysis --results results/tiny

Rules that everything downstream relies on:
  * a speed is only ever computed from rows whose output was verified;
  * the time of an implementation is the median over rounds of each round's median;
  * confidence intervals come from a two-level bootstrap (rounds, then repeats within a round), because
    two processes differ more than two calls in one process do.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import REPO_ROOT, RESULTS_DIR
from .config import DOCC_IMPLS, IMPLS, SIZE_ORDER
from .kernels import VARIANT_LABELS, VARIANTS

KEYS = ["kernel", "variant", "impl", "size_label", "n", "threads"]
N_BOOT = 5_000
# When rounds disagree, the group reports the worst thing that happened.
SEVERITY = ["ok", "n/a", "unavailable", "skipped_too_slow", "timeout", "runtime_error", "compile_error", "crashed", "incorrect"]


# ---------------------------------------------------------------------------
# Loading and summarising
# ---------------------------------------------------------------------------
def load_samples(results_dir: Path) -> dict[tuple, list[np.ndarray]]:
    """(variant, impl, size, threads) -> one array of repeat times per round."""
    out: dict[tuple, list[np.ndarray]] = {}
    for path in sorted((Path(results_dir) / "raw").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("samples_s"):
                key = (r["variant"], r["impl"], r["size_label"], int(r["threads"]))
                out.setdefault(key, []).append(np.asarray(r["samples_s"]))
    return out


def summarise(timings: pd.DataFrame, samples: dict[tuple, list[np.ndarray]] | None = None) -> pd.DataFrame:
    """One row per (variant, implementation, size, threads)."""
    rows = []
    for key, g in timings.groupby(KEYS, sort=False, dropna=False):
        row = dict(zip(KEYS, key))
        row["status"] = max(g["status"], key=SEVERITY.index)
        row["verified"] = bool(g["verified"].astype(bool).all()) and row["status"] == "ok"
        row["rounds"] = int(g["median_s"].notna().sum())
        for col in ("median_s", "first_call_s", "compile_s", "build_s"):
            row[col] = pd.to_numeric(g[col]).median()
        row["min_s"] = pd.to_numeric(g["min_s"]).min()
        row["n_repeats"] = pd.to_numeric(g["n_repeats"]).sum()
        runs = (samples or {}).get((row["variant"], row["impl"], row["size_label"], int(row["threads"])))
        if runs:
            q1, q3 = np.percentile(np.concatenate(runs), [25, 75])
            row["iqr_s"] = q3 - q1
        else:
            row["iqr_s"] = pd.to_numeric(g["iqr_s"]).median()
        medians = pd.to_numeric(g["median_s"]).dropna()
        row["round_spread"] = (medians.max() - medians.min()) / medians.median() if len(medians) > 1 else np.nan
        row["noisy"] = bool(row["iqr_s"] > 0.2 * row["median_s"]) if pd.notna(row["median_s"]) else False
        for col in ("max_abs_err", "max_rel_err", "ulp_max"):
            row[col] = pd.to_numeric(g[col]).max()
        for col in ("tol_class", "reference_impl", "error_excerpt"):
            row[col] = next((x for x in g[col] if isinstance(x, str) and x), "")
        rows.append(row)
    df = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate(VARIANTS)}
    df = df.assign(_v=df["variant"].map(order), _i=df["impl"].map(IMPLS.index), _s=df["size_label"].map(SIZE_ORDER.index))
    return df.sort_values(["_v", "_s", "threads", "_i"]).drop(columns=["_v", "_i", "_s"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Speedups
# ---------------------------------------------------------------------------
def resampled_medians(x: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """`size` draws of "resample x with replacement and take the median", without resampling.

    Resampling picks positions floor(m U) in the sorted data with m uniform U's, so the resample's median sits at
    the middle one of those U's, and the k-th smallest of m uniforms has a Beta(k, m - k + 1) distribution.
    """
    x, m = np.sort(x), len(x)
    k = (m + 1) // 2
    u = rng.beta(k, m - k + 1, size)
    lower = x[np.minimum((u * m).astype(int), m - 1)]
    if m % 2:
        return lower
    v = u + (1 - u) * rng.beta(1, m - k, size)          # the next one up is the smallest of the m - k that are left
    return (lower + x[np.minimum((v * m).astype(int), m - 1)]) / 2


def bootstrap_medians(runs: list[np.ndarray], rng: np.random.Generator, n_boot: int = N_BOOT) -> np.ndarray:
    """Bootstrap distribution of the median over rounds of the per-round median."""
    pick = rng.integers(0, len(runs), size=(n_boot, len(runs)))         # which real round stands in for each resampled one
    per_round = np.empty(pick.shape)
    for r, x in enumerate(runs):
        here = pick == r
        per_round[here] = resampled_medians(x, rng, int(here.sum()))
    return np.median(per_round, axis=1)


def _baseline_key(key: tuple, baseline: str, verified: set[tuple]) -> tuple | None:
    """The baseline row for a variant; an adapted variant may fall back on its original (same C code)."""
    variant, _, size, threads = key
    for name in (variant, VARIANTS[variant].adapted_from):
        if name and (name, baseline, size, threads) in verified:
            return (name, baseline, size, threads)
    return None


def speedups(summary: pd.DataFrame, samples: dict[tuple, list[np.ndarray]], baseline: str = "numba",
             threads: int = 1, seed: int = 0) -> pd.DataFrame:
    """median(baseline) / median(impl) for verified rows, with a 95% bootstrap interval. Above 1 is faster."""
    ok = summary[summary["verified"] & (summary["threads"] == threads)]
    med = {(r.variant, r.impl, r.size_label, r.threads): r.median_s for r in ok.itertuples()}
    boots: dict[tuple, np.ndarray] = {}

    def boot(key):
        if key not in boots:
            # a stable stream per row, so the numbers do not depend on which table asks first
            boots[key] = bootstrap_medians(samples[key], np.random.default_rng([seed, *map(ord, "|".join(map(str, key)))]))
        return boots[key]

    rows = []
    for key in med:
        base = _baseline_key(key, baseline, set(med))
        if base is None or key[1] == baseline:
            continue
        lo = hi = np.nan
        if key in samples and base in samples:
            lo, hi = np.percentile(boot(base) / boot(key), [2.5, 97.5])
        rows.append({"variant": key[0], "impl": key[1], "size_label": key[2], "threads": key[3],
                     "baseline": baseline, "speedup": med[base] / med[key], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows, columns=["variant", "impl", "size_label", "threads", "baseline", "speedup", "ci_low", "ci_high"])


def geomean(values) -> float:
    values = np.asarray(list(values), dtype=float)
    return float(np.exp(np.mean(np.log(values)))) if values.size else float("nan")


def thread_scaling(summary: pd.DataFrame) -> pd.DataFrame:
    """One thread against all cores, for verified rows measured both ways."""
    ok = summary[summary["verified"]]
    top = ok["threads"].max() if len(ok) else 1
    if top == 1:
        return pd.DataFrame(columns=["variant", "impl", "size_label", "threads", "t1_s", "tn_s", "scaling"])
    one = ok[ok["threads"] == 1].set_index(["variant", "impl", "size_label"])["median_s"]
    many = ok[ok["threads"] == top].set_index(["variant", "impl", "size_label"])["median_s"]
    both = pd.concat([one.rename("t1_s"), many.rename("tn_s")], axis=1, join="inner").reset_index()
    both["threads"] = int(top)
    both["scaling"] = both["t1_s"] / both["tn_s"]
    return both


# ---------------------------------------------------------------------------
# Compile cost
# ---------------------------------------------------------------------------
def break_even_calls(compile_s: float, baseline_s: float, impl_s: float) -> float:
    """Calls after which compiling has paid for itself; infinite if the compiled code is not faster."""
    gain = baseline_s - impl_s
    return compile_s / gain if gain > 0 else math.inf


def break_even(summary: pd.DataFrame, impl: str, baseline: str = "numpy") -> pd.DataFrame:
    ok = summary[summary["verified"] & (summary["threads"] == 1)]
    base = ok[ok["impl"] == baseline].set_index(["variant", "size_label"])["median_s"]
    rows = []
    for r in ok[ok["impl"] == impl].itertuples():
        if (r.variant, r.size_label) in base.index:
            b = float(base[(r.variant, r.size_label)])
            rows.append({"variant": r.variant, "size_label": r.size_label, "impl": impl, "baseline": baseline,
                         "compile_s": r.compile_s, "impl_s": r.median_s, "baseline_s": b,
                         "break_even_calls": break_even_calls(r.compile_s, b, r.median_s)})
    return pd.DataFrame(rows, columns=["variant", "size_label", "impl", "baseline", "compile_s", "impl_s",
                                       "baseline_s", "break_even_calls"])


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------
def correctness_matrix(timings: pd.DataFrame) -> pd.DataFrame:
    """variant x impl -> the worst status over sizes, threads and rounds."""
    ran = timings[timings["status"] != "skipped_too_slow"]
    worst = ran.groupby(["variant", "impl"])["status"].agg(lambda s: max(s, key=SEVERITY.index)).unstack()
    return worst.reindex(index=[v for v in VARIANTS if v in worst.index], columns=[i for i in IMPLS if i in worst.columns])


# ---------------------------------------------------------------------------
# The headline
# ---------------------------------------------------------------------------
def headline(summary: pd.DataFrame, timings: pd.DataFrame, samples: dict, env: dict, size: str = "M") -> dict:
    matrix = correctness_matrix(timings)
    originals = [v for v in matrix.index if VARIANTS[v].adapted_from is None]
    adapted = [v for v in matrix.index if VARIANTS[v].adapted_from]
    docc = {i: {v: matrix.loc[v, i] for v in matrix.index if pd.notna(matrix.loc[v, i])} for i in DOCC_IMPLS if i in matrix}
    head: dict = {
        "docc_version": env["packages"]["docc-compiler"],
        "backend_compiler": env["docc_backend_compiler_version"],
        "cpu": env["cpu_model"], "cores": env["cores"], "size": size,
        "n_variants": len(originals), "n_adapted": len(adapted),
        "correct": {i: sum(s.get(v) == "ok" for v in originals) for i, s in docc.items()},
        "incorrect": {i: [v for v in originals if s.get(v) == "incorrect"] for i, s in docc.items()},
        "not_compiled": {i: [v for v in originals if s.get(v) in ("compile_error", "crashed", "timeout")] for i, s in docc.items()},
        "adapted_correct": {i: sum(s.get(v) == "ok" for v in adapted) for i, s in docc.items()},
    }
    # One row per kernel variant; where the original was miscompiled, its adapted rewrite stands in.
    pool = [v for v in originals if docc.get("docc_seq", {}).get(v) == "ok"] + \
           [v for v in adapted if docc.get("docc_seq", {}).get(v) == "ok"]
    head["speedup_docc_seq_vs"] = {}
    smaller = {}
    for base in ("numba", "numba_fast", "c_O3", "c_O3_fast", "numpy"):
        s = speedups(summary, samples, base)
        m = s[(s["impl"] == "docc_seq") & (s["size_label"] == "Mminus")]
        smaller[base] = dict(zip(m["variant"], m["speedup"]))
        s = s[(s["impl"] == "docc_seq") & (s["size_label"] == size) & s["variant"].isin(pool)]
        if s.empty:
            continue
        best, worst = s.loc[s["speedup"].idxmax()], s.loc[s["speedup"].idxmin()]
        only_original = s[~s["variant"].isin(adapted)]
        by_variant = s.set_index("variant")["speedup"].to_dict()
        by_variant |= {v: x for v, x in smaller[base].items() if v in by_variant}
        head["speedup_docc_seq_vs"][base] = {
            "geomean": geomean(s["speedup"]), "n_kernels": len(s),
            "geomean_off_powers_of_two": geomean(by_variant.values()),      # stencil and matmul at Mminus
            "geomean_originals_only": geomean(only_original["speedup"]), "n_originals": len(only_original),
            "faster_on": int((s["ci_low"] > 1).sum()), "slower_on": int((s["ci_high"] < 1).sum()),
            "best": {"variant": best["variant"], "speedup": best["speedup"]},
            "worst": {"variant": worst["variant"], "speedup": worst["speedup"]},
        }
    head["compile_s"] = {}
    one = summary[(summary["threads"] == 1) & summary["compile_s"].notna() & (summary["size_label"] == size)]
    for impl in ("numba", "numba_fast", *DOCC_IMPLS):
        c = one.loc[one["impl"] == impl, "compile_s"]
        if len(c):
            head["compile_s"][impl] = {"min": c.min(), "median": c.median(), "max": c.max()}
    head["text"] = headline_text(head)
    return head


def headline_text(h: dict) -> str:
    bad = h["incorrect"].get("docc_seq", [])
    n_ok = h["correct"].get("docc_seq", 0)
    vs = h["speedup_docc_seq_vs"]
    c = h["compile_s"].get("docc_seq")
    parts = [f"On a {h['cores']}-core x86 CPU, DOCC {h['docc_version']} (offline, no remote tuning) returned correct "
             f"results on {n_ok} of {h['n_variants']} kernel variants."]
    if bad:
        parts.append(f"The other {len(bad)} compiled cleanly and returned wrong numbers, all from one bug: a running value "
                     "that starts from a literal such as `0.0` can be frozen at that literal inside a loop.")
    if h["size"] == "tiny":
        parts.append("(Tiny sizes check correctness only; their timings mostly measure call overhead.)")
    elif "numba_fast" in vs and "numba" in vs:
        f, s = vs["numba_fast"], vs["numba"]
        parts.append(f"Where the answer was right (counting {h['adapted_correct'].get('docc_seq', 0)} rewrites that avoid the bug), "
                     f"its single-thread speed was {f['geomean']:.2f}x that of Numba with fastmath, the like-for-like comparison, "
                     f"and {s['geomean']:.2f}x that of default Numba (geometric means over {f['n_kernels']} variants, size {h['size']}).")
    if c:
        parts.append(f"Cold compiles took {c['min']:.2f}-{c['max']:.2f} s.")
    return " ".join(parts)


def write_expectations(timings: pd.DataFrame, env: dict, path: Path) -> None:
    """Record what DOCC gets right and wrong at the tiny size; tests/test_impls_docc.py holds it to that."""
    matrix = correctness_matrix(timings)
    status = {v: {i: matrix.loc[v, i] for i in DOCC_IMPLS if i in matrix and pd.notna(matrix.loc[v, i])} for v in matrix.index}
    path.write_text(json.dumps({
        "docc_version": env["packages"]["docc-compiler"],
        "backend_compiler": env["docc_backend_compiler_version"],
        "repro": {v: "repro/issue_01_loop_carried_scalar.py" for v, s in status.items() if "incorrect" in s.values()},
        "status": status,
    }, indent=1))


def machine_noise(timings: pd.DataFrame, size: str = "M") -> dict:
    """How often a whole process was slow: its median against the fastest process of the same measurement."""
    t = timings[(timings["threads"] == 1) & (timings["size_label"] == size) & timings["median_s"].notna()]
    ratio = t["median_s"] / t.groupby(["variant", "impl"])["median_s"].transform("min")
    slow = ratio > 1.5
    return {"processes": len(t), "slow_share": float(slow.mean()), "slow_share_worst_round": float(slow.groupby(t["round"]).mean().max())}


def describe_run(manifest: dict) -> str:
    """How much was measured, and how long it took."""
    extra = manifest.get("extra_rounds", [])
    n, minutes = (sum(m[k] for m in (manifest, *extra)) for k in ("n_measurements", "wall_min"))
    text = f"{n:,} measurements in {minutes:.0f} minutes on {manifest['started'][:10]}: {manifest['rounds_run']} rounds of everything"
    return text + (", plus the extra rounds listed in `configs/default.yaml`" if extra else "")


# ---------------------------------------------------------------------------
def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(RESULTS_DIR))
    ap.add_argument("--write-expectations", action="store_true",
                    help="also record DOCC's per-kernel status as the baseline for the tests (use with a tiny run)")
    a = ap.parse_args(argv)
    out = Path(a.results) if Path(a.results).is_absolute() else REPO_ROOT / a.results
    timings = pd.read_csv(out / "timings.csv", keep_default_na=False, na_values=[""])
    timings["verified"] = timings["verified"].astype(str).str.lower().eq("true")
    samples = load_samples(out)
    env = json.loads((out / "env.json").read_text())

    summary = summarise(timings, samples)
    summary.to_csv(out / "summary.csv", index=False)
    tables = [speedups(summary, samples, b) for b in ("numba", "numba_fast", "c_O3", "c_O3_fast", "numpy")]
    pd.concat([t for t in tables if len(t)] or tables[:1]).to_csv(out / "speedups.csv", index=False)
    even = [break_even(summary, i, b) for i in ("numba", "numba_fast", *DOCC_IMPLS) for b in ("numpy", "python")]
    pd.concat([t for t in even if len(t)] or even[:1]).to_csv(out / "break_even.csv", index=False)
    thread_scaling(summary).to_csv(out / "scaling.csv", index=False)
    summary[["variant", "impl", "size_label", "threads", "status", "verified", "tol_class", "reference_impl", "max_abs_err",
             "max_rel_err", "ulp_max", "error_excerpt"]].to_csv(out / "correctness.csv", index=False)
    correctness_matrix(timings).to_csv(out / "correctness_matrix.csv")

    sizes = set(summary.loc[summary["verified"], "size_label"])
    head = _clean(headline(summary, timings, samples, env, size="M" if "M" in sizes else ("S" if "S" in sizes else "tiny")))
    head["noise"] = _clean(machine_noise(timings, head["size"]))
    (out / "headline.json").write_text(json.dumps(head, indent=1))
    if a.write_expectations:
        write_expectations(timings, env, RESULTS_DIR / "docc_expectations.json")
    print("\n" + correctness_matrix(timings).rename(index=VARIANT_LABELS).to_string(na_rep="-"))
    print("\n" + head["text"])
    return head


if __name__ == "__main__":
    main()
