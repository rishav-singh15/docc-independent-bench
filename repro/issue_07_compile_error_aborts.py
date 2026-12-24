"""Issue 7: when the backend compiler fails, the Python process dies instead of raising.

The easiest failure to trigger is a compiler that is not installed, which is what a new user on Ubuntu
24.04 meets first. The call sits in try/except in a child process, so this script survives to report it.
"""
import os
import signal
import subprocess
import sys
import tempfile

CHILD = """
import numpy as np
from docc.python import native

@native{options}
def add(A, B, C, N):
    for i in range(N):
        C[i] = A[i] + B[i]

try:
    add(np.ones(8), np.ones(8), np.zeros(8), 8)
except BaseException as exc:
    print("caught", type(exc).__name__)
"""


def outcome(options=""):
    env = os.environ | {"DOCC_BACKEND_COMPILER": "a-compiler-that-is-not-installed"}
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "child.py")         # a real file: DOCC reads the function's source
        with open(path, "w") as f:
            f.write(CHILD.format(options=options))
        r = subprocess.run([sys.executable, path], env=env, capture_output=True, text=True)
    if r.returncode < 0:
        return f"killed by {signal.Signals(-r.returncode).name}"
    return r.stdout.strip() or f"exit code {r.returncode}"


actual = outcome()
ok = actual == "caught RuntimeError"
print(f"default options, {os.cpu_count()} cores   EXPECTED caught RuntimeError  ACTUAL {actual}  {'PASS' if ok else 'FAIL'}")
# With one build thread the same code runs on the calling thread, and the exception arrives.
print(f"build_thread_count=1       ACTUAL {outcome('(build_thread_count=1)')}   (workaround)")
print("PASS" if ok else "FAIL")
sys.exit(not ok)
