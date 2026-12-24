import pytest

from dbench import impls, verify
from dbench.config import C_IMPLS
from dbench.kernels import VARIANTS, reference


def test_every_library_builds(c_libraries):
    assert len(c_libraries) == 18
    assert all(e["status"] == "ok" for e in c_libraries.values()), c_libraries


@pytest.mark.parametrize("impl", C_IMPLS)
@pytest.mark.parametrize("name", [n for n in VARIANTS if not impls.not_applicable(n, "c_O3")])
def test_passes_verification(name, impl, c_libraries):
    if impls.not_applicable(name, impl):
        pytest.skip(impls.not_applicable(name, impl))
    v = VARIANTS[name]
    args = v.build_args("tiny", 0)
    try:
        built = impls.build(name, impl)
    except impls.Unavailable as exc:
        pytest.skip(str(exc))
    check = verify.compare(v.outputs(built.call(*args), args), reference(v.kernel, "tiny", 0)[1], v.tol_class, impl)
    assert check.ok, check.detail
