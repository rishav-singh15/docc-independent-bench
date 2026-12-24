"""One measurement in one process: build, first call, verify, then time. Prints a single JSON line.

    python -I dbench/worker.py --variant fir_bank --impl docc_seq --size M --threads 1

A fresh process per measurement keeps implementations from sharing JIT state, thread pools or memory, and
means that a compiler that aborts takes only its own measurement down with it.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
MAX_CPP_BYTES = 200_000


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--impl", required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--min-repeats", type=int, default=20)
    ap.add_argument("--max-repeats", type=int, default=200)
    ap.add_argument("--min-total-s", type=float, default=0.5)
    ap.add_argument("--slow-call-s", type=float, default=1.0)
    ap.add_argument("--slow-warmup", type=int, default=1)
    ap.add_argument("--slow-min-repeats", type=int, default=5)
    ap.add_argument("--artifacts", default="", help="directory that receives generated C++ when DOCC gets it wrong")
    ap.add_argument("--out", default="", help="also append the JSON line to this file")
    ap.add_argument("--self-test", choices=["abort", "hang"], help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def pin_and_limit_threads(threads: int) -> list[int]:
    """Set thread counts before any numerical library loads; pin single-threaded runs to one core."""
    for var in THREAD_VARS:
        os.environ[var] = str(threads)
    if threads == 1 and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []


def save_generated_code(variant: str, impl: str, status: str, detail: str, target_dir: str) -> str:
    """Copy the C++ that DOCC generated next to a short description of what went wrong."""
    docc_tmp = os.environ.get("DOCC_TMP", "")
    sources = sorted(Path(docc_tmp).rglob("*.cpp")) if docc_tmp else []
    if not (target_dir and sources):
        return ""
    Path(target_dir).mkdir(parents=True, exist_ok=True)
    out = Path(target_dir) / f"{variant}__{impl}.cpp"
    body = "".join(p.read_text(errors="replace") for p in sources).replace(docc_tmp, "$DOCC_TMP")
    out.write_text(f"// {variant} / {impl}: {status}\n// {detail}\n\n" + body[:MAX_CPP_BYTES])
    return out.name


def run(a) -> dict:
    affinity = pin_and_limit_threads(a.threads)
    sys.path.insert(0, str(ROOT))
    from dbench import impls, kernels, verify
    from dbench.config import DOCC_IMPLS
    from dbench.timing import measure

    v = kernels.VARIANTS[a.variant]
    row = {
        "kernel": v.kernel, "variant": a.variant, "impl": a.impl, "size_label": a.size,
        "n": kernels.problem_n(v.kernel, a.size), "threads": a.threads, "round": a.round,
        "status": "ok", "verified": False, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "affinity": affinity, "error_excerpt": "",
    }
    if a.self_test == "abort":
        os.abort()
    if a.self_test == "hang":
        time.sleep(3600)

    try:
        built = impls.build(a.variant, a.impl, a.threads)
    except (impls.NotApplicable, impls.Unavailable) as exc:
        row["status"] = "n/a" if isinstance(exc, impls.NotApplicable) else "unavailable"
        row["error_excerpt"] = str(exc)
        return row
    row["build_s"] = built.build_s
    row["impl_notes"] = built.notes
    row["docc_options"] = json.dumps(built.options, sort_keys=True) if a.impl in DOCC_IMPLS else ""

    ref_source, ref = kernels.reference(v.kernel, a.size, a.seed)
    row["reference_impl"] = ref_source
    args = v.build_args(a.size, a.seed)
    pristine = None if v.idempotent else [x.copy() if hasattr(x, "copy") else x for x in args]

    def restore():
        for live, saved in zip(args, pristine):
            if hasattr(saved, "copy"):
                live[...] = saved

    # First call: for the JITs this is where compilation happens.
    try:
        t0 = time.perf_counter()
        result = built.call(*args)
        row["first_call_s"] = time.perf_counter() - t0
    except NotImplementedError as exc:
        row.update(status="compile_error", error_excerpt=f"{type(exc).__name__}: {exc}"[:2000])
        return row
    except Exception as exc:
        kind = "compile_error" if a.impl in DOCC_IMPLS or a.impl.startswith("numba") else "runtime_error"
        row.update(status=kind, error_excerpt=f"{type(exc).__name__}: {exc}"[:2000])
        return row

    check = verify.compare(v.outputs(result, args), ref, v.tol_class, a.impl)
    row.update(verified=check.ok, tol_class=check.tol_class, max_abs_err=check.max_abs_err,
               max_rel_err=check.max_rel_err, ulp_max=check.ulp_max)
    if not check.ok:
        row.update(status="incorrect", error_excerpt=check.detail[:2000])
        if a.impl in DOCC_IMPLS:
            row["codegen"] = save_generated_code(a.variant, a.impl, "incorrect", check.detail, a.artifacts)

    # Timing. A wrong answer is still timed, for the record, but analysis never uses it as a speed.
    slow = row["first_call_s"] > a.slow_call_s
    if slow and a.impl not in ("python", "numpy") and not a.impl.startswith("c_"):
        # The first call of a JIT includes compilation, so look at a second one before deciding.
        if pristine:
            restore()
        t0 = time.perf_counter()
        built.call(*args)
        slow = time.perf_counter() - t0 > a.slow_call_s
    stats = measure(
        lambda: built.call(*args),
        warmup=a.slow_warmup if slow else a.warmup,
        min_repeats=a.slow_min_repeats if slow else a.min_repeats,
        max_repeats=a.max_repeats, min_total_s=a.min_total_s,
        setup=restore if pristine else None,
    )
    row.update(stats)
    row["compile_s"] = max(0.0, row["first_call_s"] - row["median_s"])
    return row


def main(argv=None) -> int:
    a = parse_args(argv)
    line = json.dumps(run(a))
    if a.out:
        with open(a.out, "a") as f:
            f.write(line + "\n")
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
