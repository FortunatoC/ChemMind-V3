"""Unit tests: RNG capture/restore for deterministic resume."""

import random

import numpy as np
import pytest

from chemmind.determinism import capture_rng_state, restore_rng_state

pytestmark = pytest.mark.unit


def test_rng_capture_restore_roundtrip():
    random.seed(1)
    np.random.seed(1)
    state = capture_rng_state()
    a = [random.random() for _ in range(5)]
    b = np.random.rand(5)
    restore_rng_state(state)
    a2 = [random.random() for _ in range(5)]
    b2 = np.random.rand(5)
    assert a == a2
    assert np.array_equal(b, b2)