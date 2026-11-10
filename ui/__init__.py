"""AeroWF UI & Serving Application.

Pure application & deployment system. Zero knowledge of training loops.
Loads model definitions from models.AirFM, loads weights from weights/,
and provides real-time SSE streaming, runway risk analysis, and dashboard serving.
"""

from __future__ import annotations

import os
import sys

_UI_DIR = os.path.dirname(os.path.abspath(__file__))
if _UI_DIR not in sys.path:
    sys.path.insert(0, _UI_DIR)

