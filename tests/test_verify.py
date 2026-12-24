import numpy as np
import pytest

from dbench.config import tolerance_class
from dbench.verify import compare


def test_exact_match():
    r = compare(np.arange(5.0), np.arange(5.0), "strict", "numba")
    assert r.ok and r.max_abs_err == 0 and r.ulp_max == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_values_fail(bad):
    out = np.ones(4)
    out[2] = bad
    r = compare(out, np.ones(4), "fastmath", "docc_seq")
    assert not r.ok and "non-finite" in r.detail


def test_tolerance_class_depends_on_the_implementation():
    out, ref = np.array([1.0 + 1e-8]), np.array([1.0])
    assert not compare(out, ref, "reduction", "numba").ok           # 1e-9 allowed
    assert compare(out, ref, "reduction", "docc_seq").ok            # may reorder: 1e-7 allowed
    assert tolerance_class("strict", "docc_seq") == "strict"        # stencils and matmul get no slack
    assert tolerance_class("jacobian", "c_O3_fast") == "fastmath"
    assert tolerance_class("jacobian", "c_O3") == "jacobian"


def test_tiny_references_are_judged_by_absolute_error():
    out, ref = np.array([1e-15, 1.0]), np.array([1e-18, 1.0])
    r = compare(out, ref, "strict", "numba")
    assert r.ok and r.max_rel_err < 1e-12                           # not 1000


def test_one_wrong_entry_is_found_and_located():
    ref = np.ones((50, 50))
    out = ref.copy()
    out[7, 31] = 1.5
    r = compare(out, ref, "strict", "numba")
    assert not r.ok and "[7, 31]" in r.detail and "1/2500" in r.detail


def test_shape_mismatch_and_missing_outputs():
    assert not compare(np.ones(3), np.ones(4), "strict", "numba").ok
    assert not compare([np.ones(3)], [np.ones(3), np.ones(1)], "strict", "numba").ok


def test_scalars():
    assert compare(2.0, 2.0, "reduction", "python").ok
    assert not compare(-693.07, -308.88, "reduction", "docc_seq").ok
