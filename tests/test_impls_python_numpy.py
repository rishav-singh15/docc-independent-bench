import pytest

from dbench import impls, verify
from dbench.kernels import VARIANTS, reference


@pytest.mark.parametrize("impl", ["python", "numpy"])
@pytest.mark.parametrize("name", list(VARIANTS))
def test_passes_verification(name, impl):
    if name == "fir_bank" and impl == "python":
        pytest.skip("5 million interpreted multiply-adds; covered at a smaller size in test_kernels_reference")
    if impls.not_applicable(name, impl):
        with pytest.raises(impls.NotApplicable):
            impls.build(name, impl)
        return
    v = VARIANTS[name]
    args = v.build_args("tiny", 0)
    result = impls.build(name, impl).call(*args)
    check = verify.compare(v.outputs(result, args), reference(v.kernel, "tiny", 0)[1], v.tol_class, impl)
    assert check.ok, check.detail
