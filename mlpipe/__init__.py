"""mlpipe: a gated pipeline for model projects (spec -> data -> training -> export -> service -> report)."""
from .metrics import select_best  # noqa: F401  (used by training scripts for checkpoint selection)

__version__ = "0.1.0"
