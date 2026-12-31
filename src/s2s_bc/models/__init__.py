# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Space-Time Transformer bias-corrector.

`transformer_np`   : from-scratch NumPy implementation (trained in the demo, gradient-checked)
`transformer_torch`: the same model and training in PyTorch (imported only on demand)
"""
from .transformer_np import SpaceTimeTransformer, ModelConfig
from .optim import Adam

__all__ = ["SpaceTimeTransformer", "ModelConfig", "Adam"]
