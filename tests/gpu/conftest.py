"""GPU test session setup: determinism BEFORE any CUDA initialisation."""

import pytest

from chemmind.determinism import enable_determinism


@pytest.fixture(autouse=True, scope="session")
def _determinism_before_cuda():
    enable_determinism(42)
    yield