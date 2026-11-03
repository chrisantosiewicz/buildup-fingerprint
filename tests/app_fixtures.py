"""Synthetic pipeline outputs for testing the Build-Up Explorer: the same generator as the demo."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from lib.demo import TEAMS, write  # noqa: E402,F401
