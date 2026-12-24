"""Does another DOCC build get the benchmark's kernels right, and how fast is it?

    python scripts/check_kernels.py --python /path/to/venv/bin/python --record "main @ ab87b0c"
    python scripts/check_kernels.py --python ... --record ... --timed        # five runs of the sequential target

The first form adds a column to results/kernels_by_version.json, the second to results/speed_by_version.json.
Without --record they only print.
The other environment needs DOCC, numpy, scipy and pyyaml.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dbench.kernels import VARIANTS, available_sizes, reference  # noqa: E402

ONCE = ["--warmup", "0", "--min-repeats", "1", "--max-repeats", "1", "--min-total-s", "0"]


def run(python: str, variant: str, impl: str, size: str, extra: list[str]) -> dict:
    """One worker under the other environment's Python."""
    reference(VARIANTS[variant].kernel, size, 0)        # inputs and references are cached by this environment
    with tempfile.TemporaryDirectory(prefix="dbench_docc_") as tmp:
        r = subprocess.run([python, "-I", str(ROOT / "dbench" / "worker.py"), "--variant", variant, "--impl", impl, "--size", size, *extra],
                           capture_output=True, text=True, env=os.environ | {"DOCC_TMP": tmp}, timeout=600)
    return json.loads(r.stdout.splitlines()[-1]) if r.returncode == 0 else {"status": "crashed", "error_excerpt": r.stderr[-300:]}


def verdicts(python: str) -> dict:
    out = {}
    for name in VARIANTS:
        out[name] = {}
        for impl in ("docc_none", "docc_seq", "docc_omp"):
            row = run(python, name, impl, "tiny", ONCE)
            out[name][impl] = row["status"]
            print(f"{name:24s} {impl:12s} {row['status']:14s} {row.get('error_excerpt', '')[:110]}", flush=True)
    return out


def speeds(python: str) -> dict:
    out = {}
    for size in ("M", "Mminus"):
        out[size] = {}
        for name in (n for n in VARIANTS if size in available_sizes(VARIANTS[n].kernel)):
            runs = [run(python, name, "docc_seq", size, []) for _ in range(5)]
            out[size][name] = {"status": runs[0]["status"], "median_s": statistics.median(r["median_s"] for r in runs)}
            print(f"{size:7s} {name:24s} {1e3 * out[size][name]['median_s']:9.2f} ms  {runs[0]['status']}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--record", metavar="NAME", help="save the outcome under this name")
    ap.add_argument("--timed", action="store_true")
    a = ap.parse_args()
    found = speeds(a.python) if a.timed else verdicts(a.python)
    if a.record:
        path = ROOT / "results" / ("speed_by_version.json" if a.timed else "kernels_by_version.json")
        record = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps(record | {a.record: found}, indent=1))
