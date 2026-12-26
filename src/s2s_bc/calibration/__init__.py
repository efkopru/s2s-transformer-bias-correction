# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Extreme-aware training losses and spread calibration."""
from .losses import crps_loss_and_grad, tail_weights

__all__ = ["crps_loss_and_grad", "tail_weights"]
