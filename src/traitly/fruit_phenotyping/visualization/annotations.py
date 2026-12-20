# traitly/fruit_phenotyping/visualization/annotations.py

# Standard
from typing import Tuple

# Third party
import cv2
import numpy as np

# Internal
from ..morphology.structures import AxisResult, BoundingBoxResult, FruitData
from ..fruit_config import FruitConfig

def draw_axes(
    img: np.ndarray,
    axes: AxisResult,
    major_axis_color: Tuple[int, int, int] = (0, 159, 230),
    minor_axis_color: Tuple[int, int, int] = (233, 180, 86),
    axis_thickness: int = 2,
) -> None:
    """
    Draw the major and minor axes on an image in-place.
    """
    def line(a, b, color):
        cv2.line(img, tuple(map(int, np.round(a))), tuple(map(int, np.round(b))), color, axis_thickness)

    if axes.major_points is not None:
        line(*axes.major_points, major_axis_color)

    if axes.minor_points is not None:
        line(*axes.minor_points, minor_axis_color)


def draw_rotated_box(
    img: np.ndarray,
    box: BoundingBoxResult,
    box_color: Tuple[int, int, int] = (255, 180, 0),
    box_thickness: int = 3,
) -> None:
    """
    Draw the rotated bounding box on an image in-place.
    """
    cv2.drawContours(img, [box.points], 0, box_color, box_thickness)

def draw_fruit(
    img: np.ndarray,
    fruit: FruitData,
    config: FruitConfig,
) -> None:
    """
    Draw the fruit contour and centroid on an image in-place.
    """
    cv2.drawContours(img, [fruit.contour], -1, config.pericarp_ext_color, config.pericarp_ext_thickness)

    cx, cy = (round(v) for v in fruit.centroid)
    cv2.circle(img, (cx, cy), config.centroid_fruit_thickness, config.centroid_fruit_color, -1)
