# traitly/fruit_phenotyping/visualization/annotations.py

# Standard
from typing import Tuple, List

# Third party
import cv2
import numpy as np

# Internal
from ..morphology.structures import AxisResult, BoundingBoxResult, FruitData, LoculeData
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


def draw_locules(
    img: np.ndarray,
    locules: List[LoculeData],
    config: FruitConfig,
) -> None:
    """Draw locule contours and centroids on an image in-place."""

    # Draw the original contours
    for loc_data in locules:
        contour = loc_data.contour

        if len(contour) > 0:
            cv2.drawContours(img, [contour], -1, config.locule_color, config.locule_thickness)

    # Draw centroids
    for loc_data in locules:
        cx, cy = loc_data.centroid

        cv2.circle(
            img, (int(cx), int(cy)),
            radius=config.centroid_locule_thickness, color=config.centroid_locule_color, thickness=-1)


def draw_internal_pericarp(
    img: np.ndarray,
    inner_contour: np.ndarray,
    contour_color: Tuple[int, int, int] = (0, 240, 240),
    contour_thickness: int = 2,
) -> None:
    """Draw the internal pericarp contour on an image in-place."""
    if len(inner_contour) == 0:
        return

    cv2.drawContours(img, [inner_contour], -1, contour_color, contour_thickness)


#################################################################################################
# Draw fruit label
#################################################################################################

def draw_fruit_label(
    img: np.ndarray,
    fruit_contour: np.ndarray,
    sequential_id: int,
    config: FruitConfig,
    n_locules: int = 0,
) -> None:
    """
    Draw a text label annotation onto the fruit in-place.

    Computes label placement from ``cv2.boundingRect`` applied to ``fruit_contour``, then draws a semi-transparent background rectangle
    and multi-line text using ``cv2.putText``.

    Position is controlled by :attr:`~FruitConfig.label_position` and clamped to stay within image boundaries.

    Parameters
    ----------
    img : np.ndarray
        BGR image modified in-place with the background rectangle
        and text.
    fruit_contour : np.ndarray
        Fruit contour used by ``cv2.boundingRect`` to derive the
        anchor point for label placement.
    sequential_id : int
        One-based display ID shown in the annotation label.
    config : FruitConfig
        Configuration containing label position, padding, line spacing,
        opacity, and font and color settings.
    n_locules : int, optional
        Number of locules shown in the label. If 0, only the fruit ID
        is shown. Default is 0.

    Returns
    -------
    None

    Notes
    -----
    Background transparency is applied only to the region of interest (ROI) occupied by the label, avoiding a full-image copy for each fruit annotation.
    """

    # Skip label generation when disabled
    if config.label_position == 'none':
        return

    if fruit_contour is None or len(fruit_contour) == 0:
        return

    x, y, w, h = cv2.boundingRect(fruit_contour) # Not rotated; needed to determinate the label position

    # Build label text
    if n_locules == 0:
        text = f"id {sequential_id}"
    else:
        text = f"id {sequential_id}: \n{n_locules} loc"

    lines = text.split('\n')

    # Calculate text dimensions
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_sizes = [cv2.getTextSize(line, font, config.font_scale, config.font_thickness)[0] for line in lines]

    single_line_height = max(size[1] for size in text_sizes)
    num_lines = len(lines)

    total_height = (single_line_height * num_lines + config.line_spacing * (num_lines - 1))

    # Calculate max text width
    text_width = max(size[0] for size in text_sizes)

    # Calculate position based on label_position
    img_height, img_width = img.shape[:2]

    if config.label_position == 'top':
        text_x = max(10, x)
        text_y = max(total_height + 15, y - 15)
    elif config.label_position == 'bottom':
        text_x = max(10, x)
        text_y = min(img_height - 15, y + h + total_height + 15)
    elif config.label_position == 'left':
        text_x = max(10, x - text_width - config.padding * 2 - 15)
        text_y = max(total_height + 15, y + h // 2)
    elif config.label_position == 'right':
        text_x = min(img_width - text_width - config.padding * 2 - 10, x + w + 15)
        text_y = max(total_height + 15, y + h // 2)
    else:
        text_x = max(10, x)
        text_y = max(total_height + 15, y - 15)

    # Ensure text stays within bounds
    text_x = max(config.padding, min(text_x, img_width - text_width - config.padding * 2))
    text_y = max(total_height + config.padding, min(text_y, img_height - config.padding))

    # Draw background
    x1 = max(text_x - config.padding, 0)
    y1 = max(text_y - total_height - config.padding, 0)
    x2 = min(text_x + text_width + config.padding, img_width)
    y2 = min(text_y + config.padding, img_height)

    if x2 > x1 and y2 > y1:
        # Work directly on a view of the image
        roi = img[y1:y2, x1:x2]

        if config.label_opacity == 1.0:
            roi[:] = config.label_background_color

        elif config.label_opacity > 0.0:
            bg = np.full_like(roi, config.label_background_color)
            cv2.addWeighted(bg, config.label_opacity, roi, 1.0 - config.label_opacity, 0, dst=roi)

    # Draw text
    for i, line in enumerate(lines):
        y_offset = (text_y - (total_height - single_line_height) + i * (single_line_height + config.line_spacing))
        cv2.putText(img, line, (text_x, y_offset), font, config.font_scale,config.text_color, config.font_thickness, cv2.LINE_AA)
