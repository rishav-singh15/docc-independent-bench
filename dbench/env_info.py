"""Describe the machine and the toolchain, so that a number can be traced to what produced it."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import time
from importlib import metadata
from pathlib import Path

from . import REPO_ROOT


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def _first_line(cmd: list[str]) -> str:
    return (_run(cmd).splitlines() or ["not found"])[0]


def _omp_runtime() -> str:
    """The libomp that `clang -fopenmp` output will load."""
    m = re.search(r"libomp\.so\S* .*=> (\S+)", _run(["ldconfig", "-p"]))
    return str(Path(m.group(1)).resolve()) if m else "not found"


def collect() -> dict:
    cpu = {}
    for line in _run(["lscpu"]).splitlines():
        key, _, value = line.partition(":")
        cpu[key.strip()] = value.strip()
    flags = cpu.get("Flags", "").split()
    mem = re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()) if Path("/proc/meminfo").exists() else None
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    os_release = Path("/etc/os-release")
    pretty = re.search(r'PRETTY_NAME="(.*)"', os_release.read_text()) if os_release.exists() else None
    compiler = os.environ.get("DOCC_BACKEND_COMPILER", "clang++-21")
    return {
        "collected": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cpu_model": cpu.get("Model name", platform.processor()),
        "cpu_family_model_stepping": "/".join(cpu.get(k, "?") for k in ("CPU family", "Model", "Stepping")),
        "cores": int(cpu.get("CPU(s)", os.cpu_count() or 0)),
        "threads_per_core": cpu.get("Thread(s) per core", "?"),
        "virtualised": cpu.get("Hypervisor vendor", "no"),
        "l1d": cpu.get("L1d cache", "?"), "l2": cpu.get("L2 cache", "?"), "l3": cpu.get("L3 cache", "?"),
        "avx2": "avx2" in flags,
        "avx512": "avx512f" in flags,
        "simd_flags": [f for f in flags if f.startswith(("avx", "fma", "amx"))],
        "ram_gib": round(int(mem.group(1)) / 1048576, 1) if mem else None,
        "governor": governor.read_text().strip() if governor.exists() else "not readable",
        "os": pretty.group(1) if pretty else platform.platform(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "packages": {p: _version(p) for p in ("docc-compiler", "numpy", "scipy", "numba", "llvmlite", "pandas")},
        "gcc": _first_line(["gcc", "--version"]),
        "docc_backend_compiler": compiler,
        "docc_backend_compiler_version": _first_line([compiler, "--version"]) if shutil.which(compiler) else "not found",
        "openmp_runtime": _omp_runtime(),
        "docc_remote_tuning": "off (needs an access token)",
        "git_commit": _run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"]) or "not a git checkout",
    }


def write(path: str | Path) -> dict:
    info = collect()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    print(json.dumps(write(REPO_ROOT / "results" / "env.json"), indent=1))
