import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "csrc"))

from dbench.config import BenchConfig  # noqa: E402


@pytest.fixture(scope="session")
def fast_config() -> BenchConfig:
    """Settings for tests that go through a worker process: correct, not precise."""
    return BenchConfig(name="test", kernels=["all"], impls=["all"], sizes=["tiny"], threads=[1], rounds=1, warmup=0,
                       min_repeats=1, max_repeats=3, min_total_s=0.0, timeout_s=300, wait_for_quiet=False)


@pytest.fixture(scope="session")
def docc_ready():
    from dbench.impls import Unavailable
    from dbench.impls.docc_impl import check_available

    try:
        return check_available()
    except Unavailable as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="session")
def c_libraries():
    if shutil.which("gcc") is None:
        pytest.skip("gcc not found")
    import build_c

    return build_c.build_all(quiet=True)
