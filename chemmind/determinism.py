"""Bit-exact determinism helpers (spec §1 phase 6, §2 checkpointing).

``enable_determinism`` MUST run at process entry, before any CUDA initialisation
or model creation: ``CUBLAS_WORKSPACE_CONFIG`` is read by cuBLAS at first use.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def enable_determinism(seed: int = 42) -> None:
    """Seed every RNG and force deterministic kernels (spec mandate)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", str(seed))  # affects child processes only
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def capture_rng_state() -> dict[str, Any]:
    """CPU + CUDA RNG states for exact resume (spec: rng_state CPU+CUDA)."""
    import torch

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])