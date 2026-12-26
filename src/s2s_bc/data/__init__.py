# Copyright (c) 2026 Esad Kopru (https://github.com/efkopru/s2s-transformer-bias-correction). Copies must keep this notice.
# SPDX-License-Identifier: MIT
"""Data access: synthetic generator (always available) + real reanalysis loaders (optional)."""
from .synthetic import SyntheticDataset, generate_s2s_dataset, temporal_split

__all__ = ["SyntheticDataset", "generate_s2s_dataset", "temporal_split"]
