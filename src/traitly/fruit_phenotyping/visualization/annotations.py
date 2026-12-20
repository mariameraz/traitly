# traitly/fruit_phenotyping/visualization/annotations.py

# Standard
from typing import Tuple

# Third party
import cv2
import numpy as np

# Internal
from ..morphology.structures import AxisResult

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
        cv2.line(
            img,
            tuple(map(int, np.round(a))),
            tuple(map(int, np.round(b))),
            color,
            axis_thickness,
        )

    if axes.major_points is not None:
        line(*axes.major_points, major_axis_color)

    if axes.minor_points is not None:
        line(*axes.minor_points, minor_axis_color)
