"""Pytest bootstrap: make the zero-dependency ``src/`` layout importable.

The documented test commands use ``PYTHONPATH=src``; this conftest keeps
``python3 -m pytest`` working from the repository root for any invocation.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
