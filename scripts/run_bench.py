"""Run a benchmark configuration: python scripts/run_bench.py --config configs/tiny.yaml"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dbench import analysis, orchestrator  # noqa: E402
from dbench.config import BenchConfig  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/tiny.yaml")
    ap.add_argument("--output-dir", help="write somewhere other than the configuration's output_dir")
    ap.add_argument("--kernels", nargs="+", help="only these variants")
    ap.add_argument("--impls", nargs="+", help="only these implementations")
    ap.add_argument("--sizes", nargs="+", help="only these sizes")
    ap.add_argument("--threads", nargs="+", help="only these thread counts")
    ap.add_argument("--rounds", type=int, help="this many rounds")
    ap.add_argument("--append", action="store_true", help="add the rounds to existing results instead of starting over")
    ap.add_argument("--no-analysis", action="store_true")
    a = ap.parse_args()
    cfg = BenchConfig.from_yaml(a.config)
    cfg.output_dir = a.output_dir or cfg.output_dir
    cfg.kernels = a.kernels or cfg.kernels
    cfg.impls = a.impls or cfg.impls
    cfg.sizes = a.sizes or cfg.sizes
    cfg.threads = [t if t == "nproc" else int(t) for t in a.threads] if a.threads else cfg.threads
    cfg.rounds = a.rounds or cfg.rounds
    df = orchestrator.run(cfg, append=a.append)
    if not (a.append or a.kernels or a.impls or a.sizes or a.threads or a.rounds):
        for extra in cfg.extra_rounds:
            df = orchestrator.run(replace(cfg, **extra), append=True)
    print(df.groupby(["impl", "status"]).size().unstack(fill_value=0).to_string())
    if not a.no_analysis:
        analysis.main(["--results", cfg.output_dir])
