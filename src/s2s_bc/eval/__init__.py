# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Training loop and end-to-end benchmarking harness."""
from .trainer import Trainer
from .benchmark import run_benchmark

__all__ = ["Trainer", "run_benchmark"]
