"""Correctness comes first: compare an implementation's outputs with the reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import TOL, tolerance_class


@dataclass
class VerifyResult:
    ok: bool
    max_abs_err: float
    max_rel_err: float
    ulp_max: float | None
    detail: str
    tol_class: str = ""


def compare(outs, refs, kernel_tol_class: str, impl: str) -> VerifyResult:
    """Elementwise |out - ref| <= atol + rtol |ref| over every output. NaN or Inf anywhere fails.

    max_rel_err is |out - ref| / max(|ref|, atol / rtol). The floor is the magnitude at which the two
    tolerances meet; below it an entry is judged by its absolute error, so near-zero reference values
    cannot blow the ratio up.
    """
    if isinstance(outs, (int, float, np.ndarray, np.generic)):
        outs = [outs]
    if isinstance(refs, (int, float, np.ndarray, np.generic)):
        refs = [refs]
    cls = tolerance_class(kernel_tol_class, impl)
    tol = TOL[cls]
    if len(outs) != len(refs):
        return VerifyResult(False, np.inf, np.inf, None, f"{len(outs)} outputs, expected {len(refs)}", cls)

    abs_err = rel_err = ulps = 0.0
    problems = []
    for i, (out, ref) in enumerate(zip(outs, refs)):
        out = np.asarray(out, dtype=np.float64)
        ref = np.asarray(ref, dtype=np.float64)
        if out.shape != ref.shape:
            if out.size != ref.size:
                return VerifyResult(False, np.inf, np.inf, None, f"output {i}: shape {out.shape} vs {ref.shape}", cls)
            out = out.reshape(ref.shape)
        if not np.all(np.isfinite(out)):
            return VerifyResult(False, np.inf, np.inf, None, f"output {i}: {np.sum(~np.isfinite(out))} non-finite values", cls)
        diff = np.abs(out - ref)
        mag = np.abs(ref)
        bad = diff > tol["atol"] + tol["rtol"] * mag
        abs_err = max(abs_err, float(diff.max(initial=0.0)))
        rel_err = max(rel_err, float((diff / np.maximum(mag, tol["atol"] / tol["rtol"])).max(initial=0.0)))
        ulps = max(ulps, float((diff / np.spacing(np.maximum(mag, np.finfo(float).tiny))).max(initial=0.0)))
        if bad.any():
            j = np.unravel_index(int(np.argmax(diff - (tol["atol"] + tol["rtol"] * mag))), ref.shape)
            where = f"[{', '.join(map(str, j))}]" if ref.ndim else ""
            problems.append(f"output {i}{where}: got {out[j]:.17g}, expected {ref[j]:.17g} ({bad.sum()}/{bad.size} entries off)")
    return VerifyResult(not problems, abs_err, rel_err, ulps, "; ".join(problems) or "within tolerance", cls)
