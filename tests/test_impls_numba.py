import numpy as np
import pytest

from dbench import impls, verify
from dbench.impls.prange import PARALLEL_LOOP, prange_source
from dbench.kernels import VARIANTS, reference


def run(name, impl):
    v = VARIANTS[name]
    args = v.build_args("tiny", 0)
    return v.outputs(impls.build(name, impl).call(*args), args)


@pytest.mark.parametrize("impl", ["numba", "numba_fast"])
@pytest.mark.parametrize("name", list(VARIANTS))
def test_passes_verification(name, impl):
    v = VARIANTS[name]
    check = verify.compare(run(name, impl), reference(v.kernel, "tiny", 0)[1], v.tol_class, impl)
    assert check.ok, check.detail


@pytest.mark.parametrize("name", [n for n in VARIANTS if not impls.not_applicable(n, "numba_par")])
def test_parallel_equals_serial(name):
    rtol = 1e-9 if name == "matmul_loop" else 1e-12
    for a, b in zip(run(name, "numba_par"), run(name, "numba"), strict=True):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-12)


@pytest.mark.parametrize("name", list(PARALLEL_LOOP))
def test_prange_source_changes_only_the_loop_header(name):
    import inspect

    original = inspect.getsource(VARIANTS[name].fn).splitlines()
    changed = [(a, b) for a, b in zip(original, prange_source(name).splitlines(), strict=True) if a != b]
    assert changed and all(b == a.replace("range(", "prange(") for a, b in changed)
