"""CPython running the canonical source: slow, and by definition right."""

from ..kernels import VARIANTS
from . import BuiltImpl


def build(variant: str, impl: str, threads: int) -> BuiltImpl:
    return BuiltImpl(VARIANTS[variant].fn, impl, variant)
