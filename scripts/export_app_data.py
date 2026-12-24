"""Keep results/ small enough to commit and to deploy.

The app reads results/ directly, so there is nothing to convert. This checks that what it reads stays under
10 MB, and thins the raw samples if a long run pushed them over 20 MB.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
APP_FILES = ["summary.csv", "correctness.csv", "correctness_matrix.csv", "headline.json", "env.json", "run_manifest.json",
             "docc_expectations.json", "repros.json"]
APP_LIMIT, RAW_LIMIT = 10_000_000, 20_000_000


def thin(path: Path, keep: int = 40) -> None:
    """Every k-th repeat of each measurement. Summary statistics in the row were computed from all of them."""
    lines = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        samples = row.get("samples_s") or []
        if len(samples) > keep:
            row["samples_s"] = samples[:: len(samples) // keep + 1]
            row["samples_thinned_from"] = len(samples)
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    missing = [f for f in APP_FILES if not (RESULTS / f).exists()]
    total = sum((RESULTS / f).stat().st_size for f in APP_FILES if f not in missing)
    for path in (RESULTS / "raw").glob("*.jsonl"):
        if path.stat().st_size > RAW_LIMIT:
            thin(path)
            print(f"thinned {path.relative_to(ROOT)} to {path.stat().st_size / 1e6:.1f} MB")
    print(f"the app reads {total / 1e3:.0f} kB from results/" + (f"; missing: {', '.join(missing)}" if missing else ""))
    return int(bool(missing) or total > APP_LIMIT)


if __name__ == "__main__":
    sys.exit(main())
