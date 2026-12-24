"""Build docc-independent-bench.zip next to the repository: sources, results and figures, no caches or binaries."""

import argparse
import fnmatch
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"build", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".git"}
SKIP_PATHS = ("data/cache", "data/raw", "results/quick", "results/tiny")
SKIP_NAMES = ("*.so", "*.o", "*.pyc", "*.zip", ".docc_env", "secrets.toml")
REQUIRED = ("README.md", "ISSUES_FOUND.md", "LICENSE", "CHANGELOG.md", "streamlit_app.py", "requirements.txt", "requirements-dev.txt",
            "data/README_DATA.md", "repro/README.md", "results/summary.csv", "results/headline.json", "figures/headline_speedup_vs_numba.png")


def wanted(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    text = rel.as_posix()
    return (path.is_file() and not SKIP_DIRS & set(rel.parts) and not text.startswith(SKIP_PATHS)
            and not any(fnmatch.fnmatch(rel.name, pattern) for pattern in SKIP_NAMES))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT.parent / f"{ROOT.name}.zip"))
    a = ap.parse_args()
    missing = [f for f in REQUIRED if not (ROOT / f).exists()]
    if missing:
        print("missing:", ", ".join(missing))
        return 1
    files = sorted(p for p in ROOT.rglob("*") if wanted(p))
    codegen = sum(p.stat().st_size for p in files if "docc_codegen" in p.parts)
    if codegen > 1_000_000:
        print(f"artifacts/docc_codegen is {codegen / 1e6:.1f} MB; keep it under 1 MB")
        return 1
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            z.write(p, f"{ROOT.name}/{p.relative_to(ROOT).as_posix()}")
    print(f"{a.out}: {len(files)} files, {Path(a.out).stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
