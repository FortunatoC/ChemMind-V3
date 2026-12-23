"""ChemMind V3 — open-vocabulary biomedical & materials chemical NER."""

try:  # installed package metadata (uv sync)
    from importlib.metadata import version as _version

    __version__ = _version("chemmind")
except Exception:  # pragma: no cover - source tree without install
    __version__ = "3.0.0"

__all__ = ["__version__"]