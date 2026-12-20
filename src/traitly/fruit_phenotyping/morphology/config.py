"""Configuration parameters for fruit morphological analysis."""

from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass
class FruitConfig:

    # Contour settings
    contour_mode: str = 'raw'
    epsilon: float = 0.002

    # Locule settings
    min_locule_area: int = 300
    max_locule_area: Optional[int] = None
    merge_locules: bool = False
    min_locule_distance: int = 1
    max_locule_distance: int = 10

    # Pericarp settings
    num_rays: int = 180

    # Visualization settings
    plot: bool = True
    plot_size: Tuple[int, int] = (20, 10)
    font_scale: int = 1
    font_thickness: int = 2
    text_color: Tuple[int, int, int] = (0, 0, 0)
    label_background_color: Tuple[int, int, int] = (255, 255, 255)
    padding: int = 15
    line_spacing: int = 15
    centroid_fruit_thickness: int = 3
    centroid_fruit_color: Tuple[int, int, int] = (255, 255, 51)
    centroid_locule_thickness: int = 3
    centroid_locule_color: Tuple[int, int, int] = (0, 255, 255)
    label_position: str = 'top'
    pericarp_ext_color: Tuple[int, int, int] = (0, 255, 0)
    pericarp_ext_thickness: int = 2
    locule_color: Tuple[int, int, int] = (255, 0, 255)
    locule_thickness: int = 2
