"""AeroWF Training Pipeline.

Pure model-training system. Zero knowledge of UI or web serving.
Reads data from dataset directories, optimizes models from models.AirFM,
and exports checkpoints and metrics to weights/ or Results/.
"""

from __future__ import annotations
