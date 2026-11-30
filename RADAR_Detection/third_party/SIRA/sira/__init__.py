"""SIRA reproduction (arXiv:2411.02220). Reuses the RaFD repro's data/eval stack."""
import sys
from pathlib import Path

_RAFD = Path(__file__).resolve().parents[2] / "RaFD"
if str(_RAFD) not in sys.path:
    sys.path.insert(0, str(_RAFD))
