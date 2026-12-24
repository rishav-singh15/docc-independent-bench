"""Side questions that the main table raises. Writes results/extras.json. Every time is a median over five processes.

1. What does a call cost before any work happens? (It explains the small sizes.)
2. Does the version of clang behind DOCC change the answers or the speed?
3. What do you measure if you compare DOCC's options inside one script? (Issue 2 says: not what you think.)
4. Where does DOCC's lead on the FIR bank come from?
5. Why is a stencil on a 1024 x 1024 grid so much slower than on a 1000 x 1000 one? (See "The wrong culprit" in docs/NOTES.md.)

    python scripts/measure_extras.py                 all of them, on an idle machine
    python scripts/measure_extras.py --only fir      one of: overhead, options, fir, distance, clang
"""

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(var, "1")
if hasattr(os, "sched_setaffinity"):
    CORES = os.sched_getaffinity(0)

import numpy as np  # noqa: E402

from dbench import orchestrator  # noqa: E402
from dbench.analysis import geomean  # noqa: E402
from dbench.config import BenchConfig  # noqa: E402
from dbench.kernels import VARIANTS  # noqa: E402

CLANGS = ["clang++-18", "clang++-19", "clang++-20", "clang++-21"]


def add_one(x, n):
    """Next to no work: what is left is the cost of getting in and out."""
    for i in range(n):
        x[i] = x[i] + 1.0


def per_call(f, *args, batches=15, calls=2_000) -> float:
    """Microseconds."""
    f(*args)
    times = []
    for _ in range(batches):
        t0 = time.perf_counter()
        for _ in range(calls):
            f(*args)
        times.append((time.perf_counter() - t0) / calls)
    return 1e6 * statistics.median(times)


def call_overhead() -> dict:
    import ctypes
    import subprocess

    import numba
    from docc.python import native

    x = np.zeros(4)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "add_one.c"
        src.write_text("void add_one(double *x, long n) { for (long i = 0; i < n; ++i) x[i] += 1.0; }\n")
        subprocess.run(["gcc", "-O3", "-fPIC", "-shared", str(src), "-o", f"{tmp}/add_one.so"], check=True)
        c = ctypes.CDLL(f"{tmp}/add_one.so").add_one
        c.argtypes, c.restype = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"), ctypes.c_long], None
        decorated = native(target="sequential")(add_one)
        return {
            "numba": per_call(numba.njit(add_one), x, 4),
            "c_ctypes": per_call(c, x, 4),
            "docc_decorated": per_call(decorated, x, 4),
            "docc_compiled_handle": per_call(decorated.compile(x, 4), x, 4),
        }


def clang_versions(size: str = "M") -> dict:
    """Every kernel under each installed clang: same verdicts? same speed?"""
    cfg = BenchConfig(name="clang", kernels=["all"], impls=["docc_seq"], sizes=[size], threads=[1], rounds=1)
    out = {}
    found = [c for c in CLANGS if shutil.which(c)]
    saved = os.environ.get("DOCC_BACKEND_COMPILER")
    for compiler in found:
        os.environ["DOCC_BACKEND_COMPILER"] = compiler
        rows = {}
        for v in VARIANTS:
            runs = [orchestrator.run_worker({"variant": v, "impl": "docc_seq", "size_label": size, "threads": 1}, replace(cfg), r, artifacts=None)
                    for r in (1, 2, 3)]
            rows[v] = {"status": runs[0]["status"], "median_s": statistics.median(r.get("median_s") or float("nan") for r in runs)}
        out[compiler] = rows
        print(f"  {compiler}: {sum(r['status'] == 'ok' for r in rows.values())} correct, "
              f"{sum(r['status'] == 'incorrect' for r in rows.values())} incorrect")
    if saved is None:
        os.environ.pop("DOCC_BACKEND_COMPILER", None)
    else:
        os.environ["DOCC_BACKEND_COMPILER"] = saved
    newest = found[-1] if found else None
    summary = {c: geomean(out[newest][v]["median_s"] / r["median_s"] for v, r in rows.items() if r["status"] == "ok" and out[newest][v]["status"] == "ok")
               for c, rows in out.items()}
    return {"size": size, "per_compiler": out, "relative_speed_vs_" + (newest or "none"): summary,
            "same_verdicts": len({tuple(r["status"] for r in rows.values()) for rows in out.values()}) == 1}


OPTIONS = {"none": dict(target="none"), "sequential": dict(target="sequential"),
           "sequential, normalize=False": dict(target="sequential", normalize=False)}


def in_fresh_processes(args: list[str], runs: int = 5, **env: str) -> dict:
    """Run this script again as a child, several times, and take the median of each number it prints."""
    import subprocess

    found = []
    for _ in range(runs):
        with tempfile.TemporaryDirectory(prefix="dbench_docc_") as tmp:
            r = subprocess.run([sys.executable, __file__, "--child", *args], capture_output=True, text=True, check=True, env=os.environ | env | {"DOCC_TMP": tmp})
        found.append(json.loads(r.stdout.splitlines()[-1]))
    return {name: statistics.median(f[name] for f in found) for name in found[0]}


def median_ms(call, repeats=9) -> float:
    call()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(times)


def time_options(names: list[str]) -> dict:
    """Compile and time the loop matmul under each named option, all in this process."""
    from docc.python import native

    v = VARIANTS["matmul_loop"]
    args = v.build_args("M", 0)                 # the same arrays for everybody
    out = {}
    for name in names:
        kernel = native(**OPTIONS[name])(v.fn)
        kernel(*args)
        out[name] = median_ms(lambda: kernel(*args))
    return out


def options_in_one_script() -> dict:
    out = {"kernel": "matmul_loop, size M, milliseconds", "one_script": in_fresh_processes(["options", *OPTIONS]), "one_process_each": {}}
    for name in OPTIONS:
        out["one_process_each"] |= in_fresh_processes(["options", name])
    for name in OPTIONS:
        print(f"  {name:28s} in one script {out['one_script'][name]:7.1f} ms   in its own process {out['one_process_each'][name]:7.1f} ms")
    return out


def one_sweep(A, B, N):
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            B[i, j] = 0.25 * (A[i - 1, j] + A[i + 1, j] + A[i, j - 1] + A[i, j + 1])


DISTANCES = [16, 32, 64, 256, 2**12 + 16, 2**16 + 16, 2**19 + 16, 2**20 + 16]


def array_distance() -> dict:
    """The same sweep over the same two grids. Only the gap between the end of A and the start of B changes."""
    from docc.python import native

    N = 1024
    size = N * N
    block = np.zeros(2 * size + 2**19)
    first = -block.ctypes.data % 2**21 // 8
    A = block[first : first + size].reshape(N, N)
    A[:] = np.random.default_rng(0).random((N, N))
    kernels = {t: native(target=t)(one_sweep).compile(A, np.zeros((N, N)), N) for t in ("none", "sequential")}
    out = {}
    for gap in DISTANCES:
        B = block[first + size + gap // 8 :][:size].reshape(N, N)
        for t, kernel in kernels.items():
            out[f"{t} {gap}"] = median_ms(lambda k=kernel, b=B: k(A, b, N), repeats=40)
    return out


FIR_C = """
void fir(const double *restrict h, const double *restrict x, double *restrict y, long F, long L, long nx) {
    for (long f = 0; f < F; ++f)
        for (long i = L - 1; i < nx; ++i) {
            double acc = 0.0;
            for (long k = 0; k < L; ++k) acc += h[f * L + k] * x[i - k];
            y[f * nx + i] = acc;
        }
}
"""


def fir_unsigned(h, x, y, F, L, nx):
    """An unsigned index cannot be negative, so Numba drops its wraparound check."""
    for f in range(F):
        for i in range(L - 1, nx):
            acc = 0.0
            for k in range(L):
                acc += h[f, k] * x[np.uint64(i - k)]
            y[f, i] = acc


def fir_gathers() -> dict:
    """Vector loads that collect scattered elements, counted in Numba's machine code for both kinds of index."""
    import re

    import numba

    out = {}
    for name, fn in (("Numba fastmath", VARIANTS["fir_bank"].fn), ("Numba fastmath, unsigned index", fir_unsigned)):
        compiled = numba.njit(fastmath=True)(fn)
        compiled(*VARIANTS["fir_bank"].build_args("tiny", 0))
        out[name] = sum(len(re.findall(r"\bvgather", asm)) for asm in compiled.inspect_asm().values())
    return out


def fir_lead() -> dict:
    """The same C under four builds, and Numba with and without its negative-index check."""
    import ctypes
    import subprocess

    import numba

    F64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    v = VARIANTS["fir_bank"]
    args = v.build_args("M", 0)
    out = {}
    fast = ["-O3", "-march=native", "-ffast-math"]
    clang = os.environ.get("DOCC_BACKEND_COMPILER", "clang++-21")
    docc_flags = ["-O3", "-march=native", "-mprefer-vector-width=512", "-ffp-contract=fast", "-fassociative-math", "-freciprocal-math", "-fno-signed-zeros", "-funroll-loops"]
    builds = {"gcc -O3 -ffast-math": ["gcc", *fast], "gcc, 512-bit vectors": ["gcc", *fast, "-mprefer-vector-width=512"],
              "clang -O3 -ffast-math": [clang, "-x", "c", *fast], "clang with DOCC's flags": [clang, "-x", "c", *docc_flags]}
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "fir.c").write_text(FIR_C)
        for i, (name, cmd) in enumerate(builds.items()):
            lib = f"{tmp}/fir{i}.so"
            subprocess.run([*cmd, "-fPIC", "-shared", f"{tmp}/fir.c", "-o", lib], check=True)
            fn = ctypes.CDLL(lib).fir
            fn.argtypes, fn.restype = [F64, F64, F64, ctypes.c_long, ctypes.c_long, ctypes.c_long], None
            out[name] = median_ms(lambda: fn(*args))

    out["Numba fastmath"] = median_ms(lambda f=numba.njit(fastmath=True)(v.fn): f(*args))
    out["Numba fastmath, unsigned index"] = median_ms(lambda f=numba.njit(fastmath=True)(fir_unsigned): f(*args))
    from docc.python import native

    out["DOCC sequential"] = median_ms(lambda f=native(target="sequential")(v.fn): f(*args))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=["overhead", "options", "fir", "distance", "clang"], default=["overhead", "options", "fir", "distance", "clang"])
    ap.add_argument("--child", nargs="+", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        what, *names = a.child
        print(json.dumps({"options": lambda: time_options(names), "fir": fir_lead, "overhead": call_overhead, "distance": array_distance}[what]()))
        sys.exit()
    from dbench.impls.docc_impl import check_available

    print("backend compiler:", check_available())
    path = ROOT / "results" / "extras.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {max(CORES)})
    if "overhead" in a.only:
        print("cost of a call")
        record["call_overhead_us"] = in_fresh_processes(["overhead"])
        for name, value in record["call_overhead_us"].items():
            print(f"  {name:22s} {value:8.2f} us per call")
    if "options" in a.only:
        print("comparing options")
        record["options"] = options_in_one_script()
    if "fir" in a.only:
        print("the FIR bank, size M")
        record["fir"] = in_fresh_processes(["fir"])
        for name, value in record["fir"].items():
            print(f"  {name:32s} {value:7.1f} ms")
        record["fir_gathers"] = fir_gathers()
        print("  gather instructions:", record["fir_gathers"])
    if "distance" in a.only:
        print("one stencil sweep, 1024 x 1024, by the gap between the two arrays")
        times = in_fresh_processes(["distance"])
        small_pages = in_fresh_processes(["distance"], NUMPY_MADVISE_HUGEPAGE="0")
        record["array_distance"] = [{"gap_bytes": g, "none_ms": times[f"none {g}"], "sequential_ms": times[f"sequential {g}"],
                                     "none_without_huge_pages_ms": small_pages[f"none {g}"]} for g in DISTANCES]
        for r in record["array_distance"]:
            print(f"  {r['gap_bytes']:9,d} bytes   none {r['none_ms']:6.2f} ms   sequential {r['sequential_ms']:6.2f} ms   "
                  f"none, no huge pages {r['none_without_huge_pages_ms']:6.2f} ms")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, CORES)
    if "clang" in a.only:
        print("clang versions")
        record["clang_versions"] = clang_versions()
    path.write_text(json.dumps(record, indent=1))
