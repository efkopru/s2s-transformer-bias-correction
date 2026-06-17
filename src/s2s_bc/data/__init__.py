"""Data access: synthetic generator (always available) + real reanalysis loaders (optional)."""
from .synthetic import SyntheticDataset, generate_s2s_dataset, temporal_split

__all__ = ["SyntheticDataset", "generate_s2s_dataset", "temporal_split"]
