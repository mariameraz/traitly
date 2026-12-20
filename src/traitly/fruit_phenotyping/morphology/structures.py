from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

@dataclass
class AxisResult:
    major_cm: float
    minor_cm: float
    major_px: float
    minor_px: float

    major_points: Optional[
        Tuple[np.ndarray, np.ndarray]
    ] = None

    minor_points: Optional[
        Tuple[np.ndarray, np.ndarray]
    ] = None


@dataclass
class BoundingBoxResult:
    length_cm: float
    width_cm: float
    length_px: float
    width_px: float
    points: np.ndarray

@dataclass
class FruitData:
    contour_id: int
    contour: np.ndarray
    centroid: Tuple[float, float]
