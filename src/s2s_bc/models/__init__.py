"""Space-Time Transformer bias-corrector.

`transformer_np`  : from-scratch NumPy implementation (trainable in the demo, gradient-checked)
`transformer_torch`: parity PyTorch implementation for GPU / production (imported lazily)
"""
from .transformer_np import SpaceTimeTransformer, ModelConfig
from .optim import Adam

__all__ = ["SpaceTimeTransformer", "ModelConfig", "Adam"]
