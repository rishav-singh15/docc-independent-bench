"""DOCC through its public Python entry point, `docc.python.native`.

Compiled code lands under $DOCC_TMP. The worker always points that at an empty directory, so every
measured compile is a cold one.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import fields

from ..kernels import VARIANTS
from . import BuiltImpl, Unavailable

DEFAULT_COMPILER = "clang++-21"


def _option_names() -> set[str]:
    from docc.compiler import DoccOptions

    return {f.name for f in fields(DoccOptions)}


def options_for(impl: str) -> dict:
    """Keyword options for @native, limited to what the installed version understands."""
    known = _option_names()
    if impl == "docc_none":
        return {"target": "none"}
    options = {"target": "openmp" if impl == "docc_omp" else "sequential"}
    if "category" in known:
        options["category"] = "desktop"
    if impl == "docc_seq_nonorm" and "normalize" in known:
        options["normalize"] = False
    if impl == "docc_seq_strict":
        # The FP switches DOCC exposes. They do not remove -fassociative-math and friends from the clang
        # command line, so "strict" here means "no SDFG-level FMA contraction", not IEEE evaluation.
        for name in ("fp_contract", "fuse_fma", "approximate_math"):
            if name in known:
                options[name] = False
    return options


def check_available() -> str:
    """The backend compiler that will be used, or Unavailable with the reason."""
    try:
        import docc.python  # noqa: F401
    except Exception as exc:
        raise Unavailable(f"docc cannot be imported: {type(exc).__name__}: {exc}") from exc
    compiler = os.environ.get("DOCC_BACKEND_COMPILER", DEFAULT_COMPILER)
    if shutil.which(compiler) is None:
        # Calling DOCC without its compiler aborts the interpreter (issue 7), so look first.
        raise Unavailable(f"backend compiler {compiler!r} not found (set DOCC_BACKEND_COMPILER)")
    return compiler


def build(variant: str, impl: str, threads: int) -> BuiltImpl:
    compiler = check_available()
    from docc.python import native

    options = options_for(impl)
    return BuiltImpl(native(**options)(VARIANTS[variant].fn), impl, variant,
                     notes=f"backend compiler {compiler}", options=options)
