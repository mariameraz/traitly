"""Configuration parameters for fruit morphological analysis."""

from dataclasses import dataclass
from typing import Optional

from ..visualization.config import VisualizationConfig

@dataclass
class MorphologyConfig:
    # Contour settings
    contour_mode: str = 'raw'
    epsilon: float = 0.002

    # Locule settings
    min_locule_area: int = 300
    max_locule_area: Optional[int] = None

    # Pericarp settings
    num_rays: int = 180


@dataclass
class FruitConfig(VisualizationConfig, MorphologyConfig):
    """Combined fruit morphology and visualization configuration."""
