"""Issue 10: every kernel links against OpenBLAS, and the openmp target also needs libomp.

The Linux install steps ask only for clang 21, so a fresh machine stops at
`/usr/bin/ld: cannot find -lopenblas`. This script needs the libraries installed. It compiles a vector
add, which contains no linear algebra at all, and lists what the result depends on.
artifacts/link_failure_clean_machine.log shows the failure on a machine without them.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from docc.python import native


def add(A, B, C, N):
    for i in range(N):
        C[i] = A[i] + B[i]


def libraries(target):
    with tempfile.TemporaryDirectory() as folder:
        native(target=target)(add).compile(np.ones(8), np.ones(8), np.zeros(8), 8, output_folder=f"{folder}/out")
        lib = next(Path(folder).rglob("*.so"))
        text = subprocess.run(["readelf", "-d", str(lib)], capture_output=True, text=True, check=True).stdout
    return [line.split("[")[1].rstrip("]") for line in text.splitlines() if "(NEEDED)" in line]


ok = True
for target in ("none", "sequential", "openmp"):
    needed = [n for n in libraries(target) if n.startswith(("libopenblas", "libomp"))]
    good = not any(n.startswith("libopenblas") for n in needed)
    ok &= good
    print(f"{target:10s} EXPECTED no BLAS dependency  ACTUAL needs {', '.join(needed) or 'neither'}  {'PASS' if good else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(not ok)
