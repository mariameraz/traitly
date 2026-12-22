"""Configuration parameters for fruit visualization."""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class VisualizationConfig:

    # Plot settings
    plot: bool = True
    plot_size: Tuple[int, int] = (20, 10)

    # Label settings
    font_scale: float = 1
    font_thickness: int = 2
    text_color: Tuple[int, int, int] = (0, 0, 0)
    label_background_color: Tuple[int, int, int] = (255, 255, 255)
    label_opacity: float = 0.5
    label_position: str = "top"
    padding: int = 15
    line_spacing: int = 15

    # Fruit centroid
    centroid_fruit_thickness: int = 3
    centroid_fruit_color: Tuple[int, int, int] = (255, 255, 51)

    # Locule centroids
    centroid_locule_thickness: int = 3
    centroid_locule_color: Tuple[int, int, int] = (0, 255, 255)

    # Fruit contour
    pericarp_ext_color: Tuple[int, int, int] = (0, 255, 0)
    pericarp_ext_thickness: int = 2

    # Locule contours
    locule_color: Tuple[int, int, int] = (255, 0, 255)
    locule_thickness: int = 2
