"""Compile csrc/*.c into build/lib<kernel>_<variant>.so and write build/manifest.json.

    python csrc/build_c.py            # build everything that is missing or out of date
    python csrc/build_c.py --force
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "csrc", ROOT / "build"

BASE = ["-O3", "-march=native", "-std=c11", "-fPIC", "-shared"]
VARIANTS = {
    "c_O3": BASE,
    "c_O3_fast": BASE + ["-ffast-math"],
    "c_O3_omp": BASE + ["-fopenmp"],
}
LINK = {"matmul": ["-lopenblas"]}


def build_one(cc: str, src: Path, variant: str, force: bool, old: dict) -> dict:
    lib = OUT / f"lib{src.stem}_{variant}.so"
    links = LINK.get(src.stem, [])
    cmd = [cc, *VARIANTS[variant], str(src), "-o", str(lib), *links, "-lm"]
    shown = " ".join([cc, *VARIANTS[variant], f"csrc/{src.name}", *links, "-lm"])
    key = f"{src.stem}_{variant}"
    if not force and lib.exists() and lib.stat().st_mtime > src.stat().st_mtime and old.get(key, {}).get("status") == "ok":
        return old[key]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    if r.returncode and links:
        # No BLAS on this machine: build the loops anyway and leave the BLAS wrapper out.
        cmd = [c for c in cmd if c not in links] + ["-DNO_CBLAS"]
        shown = shown.replace(" " + " ".join(links), "") + " -DNO_CBLAS"
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True)
        seconds = time.perf_counter() - t0
    return {
        "status": "ok" if r.returncode == 0 else "error",
        "path": str(lib),
        "command": shown,
        "seconds": round(seconds, 4),
        "error": r.stderr[-2000:],
    }


def build_all(force: bool = False, quiet: bool = False) -> dict:
    cc = os.environ.get("CC", "gcc")
    if shutil.which(cc) is None:
        raise FileNotFoundError(f"C compiler {cc!r} not found")
    OUT.mkdir(exist_ok=True)
    manifest_path = OUT / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest = {}
    for src in sorted(SRC.glob("*.c")):
        for variant in VARIANTS:
            entry = build_one(cc, src, variant, force, old)
            manifest[f"{src.stem}_{variant}"] = entry
            if not quiet:
                print(f"{entry['status']:5s} {entry['seconds']:.2f}s  {entry['command']}")
            if entry["status"] != "ok" and not quiet:
                print(entry["error"], file=sys.stderr)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    result = build_all(ap.parse_args().force)
    sys.exit(any(e["status"] != "ok" for e in result.values()))
