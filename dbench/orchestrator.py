"""Schedule workers: one at a time, in a random order that changes every round, surviving crashes and hangs."""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from . import ARTIFACTS_DIR, REPO_ROOT, env_info, impls, inputs, kernels
from .config import C_IMPLS, DOCC_IMPLS, IMPLS, PARALLEL_IMPLS, SIZE_ORDER, BenchConfig

WORKER = REPO_ROOT / "dbench" / "worker.py"
COLUMNS = [
    "kernel", "variant", "impl", "size_label", "n", "threads", "round", "status", "first_call_s", "compile_s",
    "build_s", "median_s", "iqr_s", "min_s", "mean_s", "n_repeats", "verified", "max_abs_err", "max_rel_err",
    "ulp_max", "reference_impl", "tol_class", "docc_options", "error_excerpt", "load_before", "load_after",
    "wall_s", "timestamp",
]


def n_cores() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def load1() -> float:
    return os.getloadavg()[0]


def uses_threads(variant: str, impl: str) -> bool:
    """Whether a run with more than one thread is a different experiment from a run with one."""
    if impl in PARALLEL_IMPLS:
        return True
    # A BLAS call threads by itself.
    if variant == "matmul_at":
        return impl != "python"
    return impl == "numpy" and variant == "matmul_loop"


def job_list(cfg: BenchConfig) -> tuple[list[dict], list[dict]]:
    """(jobs to run, rows that explain what is not run and why)."""
    names = list(kernels.VARIANTS) if cfg.kernels == ["all"] else cfg.kernels
    wanted = IMPLS if cfg.impls == ["all"] else cfg.impls
    threads = sorted({n_cores() if t == "nproc" else int(t) for t in cfg.threads})
    jobs, skipped = [], []
    for name in names:
        v = kernels.VARIANTS[name]
        sizes = [s for s in SIZE_ORDER if s in cfg.sizes and s in kernels.available_sizes(v.kernel)]
        if "ladybug" in sizes and inputs.fetch_ladybug(download=True) is None:
            sizes.remove("ladybug")
        for impl in wanted:
            for size in sizes:
                if size not in cfg.only_sizes.get(impl, sizes):
                    continue
                base = dict(kernel=v.kernel, variant=name, impl=impl, size_label=size,
                            n=kernels.problem_n(v.kernel, size))
                why = impls.not_applicable(name, impl)
                if why or impls.skipped(name, impl, size):
                    skipped.append(base | dict(threads=1, round=0, verified=False,
                                               status="n/a" if why else "skipped_too_slow",
                                               error_excerpt=why or impls.skipped(name, impl, size)))
                    continue
                for t in threads:
                    if t == 1 or uses_threads(name, impl):
                        jobs.append(base | dict(threads=t))
    return jobs, skipped


def run_worker(job: dict, cfg: BenchConfig, round_no: int, artifacts: Path | None = ARTIFACTS_DIR,
               extra: list[str] | None = None) -> dict:
    """Run one job in its own process group. Crashes and timeouts become rows, not exceptions."""
    cmd = [sys.executable, "-I", str(WORKER), "--variant", job["variant"], "--impl", job["impl"],
           "--size", job["size_label"], "--threads", str(job["threads"]), "--round", str(round_no),
           "--seed", str(cfg.seed), "--warmup", str(cfg.warmup), "--min-repeats", str(cfg.min_repeats),
           "--max-repeats", str(cfg.max_repeats), "--min-total-s", str(cfg.min_total_s),
           "--slow-call-s", str(cfg.slow_call_s), "--slow-warmup", str(cfg.slow_warmup),
           "--slow-min-repeats", str(cfg.slow_min_repeats)]
    if artifacts:
        cmd += ["--artifacts", str(artifacts)]
    cmd += extra or []

    docc_tmp = tempfile.mkdtemp(prefix="dbench_docc_")
    env = os.environ | {"DOCC_TMP": docc_tmp}
    for flag in ("DOCC_REUSE_BINARIES", "DOCC_REUSE_SOURCES", "DOCC_CI", "DOCC_DEBUG"):
        env.pop(flag, None)
    row = job | {"round": round_no, "verified": False, "load_before": load1()}
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                            start_new_session=True, cwd=REPO_ROOT)
    try:
        out, err = proc.communicate(timeout=cfg.timeout_s)
        if proc.returncode == 0:
            row |= json.loads(out.strip().splitlines()[-1])
        else:
            code = proc.returncode
            name = signal.Signals(-code).name if code < 0 else f"exit code {code}"
            row |= {"status": "crashed", "error_excerpt": f"{name}\n{err[-5000:]}"}
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)         # the worker may have a compiler running underneath it
        proc.communicate()
        row |= {"status": "timeout", "error_excerpt": f"no result after {cfg.timeout_s} s"}
    finally:
        shutil.rmtree(docc_tmp, ignore_errors=True)
    return row | {"wall_s": time.perf_counter() - t0, "load_after": load1()}


def run_quiet(job: dict, cfg: BenchConfig, round_no: int, limit: float) -> dict:
    """Wait for a quiet machine, and repeat a measurement that something else disturbed."""
    for attempt in range(3):
        waited = 0
        while load1() > limit and waited < 120:
            time.sleep(5)
            waited += 5
        row = run_worker(job, cfg, round_no)
        if row["load_before"] <= limit or attempt == 2:
            row["attempts"] = attempt + 1
            return row
    raise AssertionError("unreachable")


def key(row: dict) -> tuple:
    return row["variant"], row["impl"], row["size_label"], row["threads"]


def thin_out(jobs: list[dict], cfg: BenchConfig, step: int) -> tuple[list[dict], str]:
    """The three pre-agreed ways to make a long run shorter, applied in this order."""
    if step == 1:
        slow = ("python", "numpy", "c_O3_fast")
        return [j for j in jobs if not (j["size_label"] == "L" and j["impl"] in slow)], \
            "dropped size L for python, numpy and c_O3_fast"
    if step == 2:
        cfg.rounds = min(cfg.rounds, 2)
        return jobs, "reduced to 2 rounds"
    return [j for j in jobs if j["threads"] == 1 or kernels.VARIANTS[j["variant"]].parallel_safe], \
        "dropped multi-threaded runs of kernels whose loops are serial"


def run(cfg: BenchConfig, progress: bool = True, append: bool = False) -> pd.DataFrame:
    """Run a configuration. With append=True, add rounds to the results that are already there."""
    out_dir = REPO_ROOT / cfg.output_dir
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{cfg.name}.jsonl"
    earlier = pd.read_csv(out_dir / "timings.csv", keep_default_na=False, na_values=[""]) if append else None
    manifest_path = out_dir / "run_manifest.json"
    if not append:
        raw_path.unlink(missing_ok=True)

    jobs, skipped = job_list(cfg)
    if append:
        jobs, skipped = [j for j in jobs if j["impl"] not in cfg.once], []
    if any(j["impl"] in C_IMPLS for j in jobs):
        sys.path.insert(0, str(REPO_ROOT / "csrc"))
        import build_c

        build_c.build_all(quiet=True)
    for kernel, size in sorted({(j["kernel"], j["size_label"]) for j in jobs}):
        kernels.reference(kernel, size, cfg.seed)           # inputs and references are cached up front
    for j in [j for j in jobs if j["impl"] in DOCC_IMPLS][:1]:
        run_worker(j, cfg, 0, artifacts=None)               # bring clang into the page cache

    if not append:
        env_info.write(out_dir / "env.json")
    limit = n_cores() + 0.5 if cfg.wait_for_quiet else float("inf")
    rng = random.Random(cfg.seed)
    manifest = {"config": cfg.as_dict(), "n_jobs_per_round": len(jobs), "reductions": [], "reruns": 0,
                "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    rows = list(skipped)
    t_start = time.perf_counter()
    first = round_no = int(earlier["round"].max()) if append else 0
    while round_no < first + cfg.rounds:
        round_no += 1
        rng.shuffle(jobs)
        t_round = time.perf_counter()
        for i, job in enumerate(jobs, 1):
            row = run_quiet(job, cfg, round_no, limit)
            manifest["reruns"] += row.get("attempts", 1) - 1
            rows.append(row)
            with raw_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            if progress:
                ms = f"{row['median_s'] * 1e3:10.3f} ms" if row.get("median_s") else " " * 13
                print(f"r{round_no} {i:4d}/{len(jobs)} {row['variant']:24s} {row['impl']:15s} {row['size_label']:7s} "
                      f"t={row['threads']} {row['status']:13s} {ms}  [{(time.perf_counter() - t_start) / 60:.1f} min]",
                      flush=True)
        if round_no == 1 and cfg.rounds > 1 and not append:
            spent = (time.perf_counter() - t_round) / 60
            cost = {key(r): r["wall_s"] / 60 for r in rows if "wall_s" in r}
            jobs = [j for j in jobs if j["impl"] not in cfg.once]

            def projection() -> float:
                return spent + (cfg.rounds - 1) * sum(cost[key(j)] for j in jobs)

            manifest["projected_min_after_round_1"] = round(projection(), 1)
            for step in (1, 2, 3):
                if projection() <= cfg.budget_min:
                    break
                jobs, what = thin_out(jobs, cfg, step)
                manifest["reductions"].append({"step": what, "new_projection_min": round(projection(), 1)})
    done = {"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rounds_run": round_no - first,
            "wall_min": round((time.perf_counter() - t_start) / 60, 1), "n_measurements": len(rows) - len(skipped)}
    if append:
        manifest = json.loads(manifest_path.read_text())
        manifest.setdefault("extra_rounds", []).append(
            done | {"sizes": cfg.sizes, "threads": cfg.threads, "impls": cfg.impls, "kernels": cfg.kernels})
    else:
        manifest |= done

    df = pd.DataFrame(rows)
    for col in COLUMNS:
        if col not in df:
            df[col] = pd.NA
    df = df[COLUMNS]
    if append:
        df = pd.concat([earlier, df], ignore_index=True)
    df.to_csv(out_dir / "timings.csv", index=False)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return df
