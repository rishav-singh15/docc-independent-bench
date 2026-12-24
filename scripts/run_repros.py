"""Run every repro/issue_*.py, and repro/main_vectorisation.py, and say which issues are still there.

    python scripts/run_repros.py                                                                      only prints
    python scripts/run_repros.py --record "docc-compiler 0.9.0"                                       also saves
    python scripts/run_repros.py --python /path/to/other/venv/bin/python --record "main @ ab87b0c"    another DOCC

Exit code 1 from a repro means "the issue is still there"; 0 means it is gone. --record adds or replaces one column in
results/repros.json, which is how the same scripts are compared across DOCC versions. The tables in ISSUES_FOUND.md
come from that file, so run scripts/make_figures.py --docs afterwards.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "from importlib.metadata import version; print(version('docc-compiler'))"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--record", metavar="NAME", help="save the outcome in results/repros.json under this name")
    ap.add_argument("--only", nargs="*", default=[], help="substrings of the scripts to run")
    a = ap.parse_args()

    version = subprocess.run([a.python, "-c", VERSION], capture_output=True, text=True).stdout.strip()
    results = {}
    for script in [*sorted((ROOT / "repro").glob("issue_*.py")), ROOT / "repro" / "main_vectorisation.py"]:
        if a.only and not any(s in script.name for s in a.only):
            continue
        with tempfile.TemporaryDirectory(prefix="dbench_repro_") as tmp:
            r = subprocess.run([a.python, str(script)], capture_output=True, text=True, timeout=600,
                               env=os.environ | {"DOCC_TMP": tmp}, cwd=tmp)
        issue = script.name.startswith("issue_")
        status = {0: "gone" if issue else "measured", 1: "present" if issue else "script error"}.get(r.returncode, f"script error ({r.returncode})")
        results[script.stem] = {"status": status, "exit_code": r.returncode, "output": r.stdout.strip().splitlines(),
                                **({"stderr": r.stderr[-1500:]} if r.returncode not in (0, 1) else {})}
        print(f"== {script.name}: {status}")
        print("\n".join("   " + line for line in r.stdout.strip().splitlines()))
    issues = [r["status"] for name, r in results.items() if name.startswith("issue_")]
    print(f"\ndocc-compiler {version}: {issues.count('present')} of {len(issues)} issues present")
    if a.record:
        path = ROOT / "results" / "repros.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        old = record.get(a.record, {})
        record[a.record] = old | {"docc_version": version, "backend_compiler": os.environ.get("DOCC_BACKEND_COMPILER", "clang++-21"),
                                  "run": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "results": old.get("results", {}) | results}
        path.write_text(json.dumps(record, indent=1))
        print(f"saved in results/repros.json as {a.record!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
