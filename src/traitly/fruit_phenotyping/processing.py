# traitly/fruit_phenotyping/processing.py
"""
Contour processing and pericarp measurement utilities for fruit phenotyping.

Provides functions to extract and transform fruit contours, compute
locule geometry, calculate internal pericarp areas, and estimate radial
pericarp thickness. Designed to be called from
:func:`~traitly.fruit_phenotyping.analysis.analyze_fruits_morphology`
and its sub-functions.

All area and distance outputs are returned in both pixel and centimetre
units via ``px_per_cm``; when ``None`` or invalid, centimetre values
are ``NaN``.
"""
# Standard
from typing import List, Dict, Tuple, Optional
import math

# Third-party
import cv2
import numpy as np

# Internal imports
from traitly.utils.constants import label_positions
from .segmentation.contours import (
    get_internal_pericarp_contour,
    contour_pixel_area,
    locule_pixel_area,
)


#################################################################################################
# Get internal pericarp area and draw it
#################################################################################################

def get_internal_pericarp_area(
    locules: List[int],
    contours: List[np.ndarray],
    px_per_cm: Optional[float] = None,
    img: Optional[np.ndarray] = None,
    draw_inner_pericarp: bool = False,
    contour_thickness: int = 2,
    contour_color: Tuple[int, int, int] = (0, 240, 240),
    dilation_factor: Optional[float] = None,
    img_shape: Optional[Tuple] = None,
    fruit_id: Optional[int] = None
) -> Tuple[float, float]:
    if dilation_factor is not None and dilation_factor <= 0:
        raise ValueError(f"dilation_factor must be positive, got {dilation_factor}")

    if draw_inner_pericarp and img is None:
        raise ValueError("img cannot be None when draw_inner_pericarp=True")

    if not locules:
        return np.nan, np.nan, np.array([])

    hull = get_internal_pericarp_contour(
        locules,
        contours,
        dilation_factor=dilation_factor,
        img_shape=img_shape,
        fruit_id=fruit_id
    )

    if len(hull) == 0:
        return np.nan, np.nan, np.array([])

    if draw_inner_pericarp:
        cv2.drawContours(img, [hull], -1, contour_color, contour_thickness)

    #area_px2 = cv2.contourArea(hull)
    area_px2 = contour_pixel_area(hull)

    if px_per_cm is not None and isinstance(px_per_cm, (int, float)) and px_per_cm > 0:
        area_cm2 = area_px2 / (px_per_cm ** 2)
    else:
        area_cm2 = np.nan

    return area_cm2, area_px2, hull


###########################################################################################
# Simplified image annotation - use when calling FruitInternalAnalyzer.analyze_color() only
###########################################################################################

def annotate_all_fruits(
    fruit_locule_map: Dict[int, List[int]],
    contours: List[np.ndarray],
    annotated_img: np.ndarray,
    font_scale: float = 2,
    font_thickness: int = 2,
    pericarp_ext_color: Tuple[int, int, int] = (0, 255, 0),
    pericarp_ext_thickness: int = 2,
    pericarp_int_color: Tuple[int, int, int] = (255, 255, 0),
    pericarp_int_thickness: int = 2,
    locule_thickness: int = 2,
    locule_color: Tuple[int, int, int] = (255, 0, 255),
    label_position: str = 'left',
    margin: int = 10,
    text_color: Tuple[int, int, int] = (0, 0, 0),
    label_background_color: Tuple[int, int, int] = (255, 255, 255),
    label_opacity: float = 0.7,
    verbose: bool = True,
    dilation_factor: Optional[float] = None
) -> None:
    """
    Draw contours and text annotations for all fruits in a single pass.

    For each fruit in ``fruit_locule_map``, draws the outer fruit
    contour, all locule contours, and a semi-transparent text label
    showing the sequential ID and locule count. Label placement is
    controlled by ``label_position`` and clamped within image boundaries.

    Parameters
    ----------
    fruit_locule_map : dict of {int : list of int}
        Mapping from fruit contour index to list of locule contour
        indices.
    contours : list of np.ndarray
        Full list of all detected contours.
    annotated_img : np.ndarray
        BGR image modified in-place with contours and text labels.
    font_scale : float, optional
        Font scale for annotation text. Default is 2.
    font_thickness : int, optional
        Thickness of annotation text. Default is 2.
    pericarp_ext_color : tuple of int, optional
        BGR color for fruit contours. Default is ``(0, 255, 0)``.
    pericarp_ext_thickness : int, optional
        Line thickness for fruit contours. Default is 2.
    locule_thickness : int, optional
        Line thickness for locule contours. Default is 2.
    locule_color : tuple of int, optional
        BGR color for locule contours. Default is ``(255, 0, 255)``.
    label_position : str, optional
        Position of the text label relative to the fruit bounding box.
        One of ``'top'``, ``'bottom'``, ``'left'``, ``'right'``, ``'none'``.
        Default is ``'left'``.
    margin : int, optional
        Pixel padding around label backgrounds and boundary clamping.
        Default is 10.
    text_color : tuple of int, optional
        BGR color for annotation text. Default is ``(0, 0, 0)``.
    label_background_color : tuple of int, optional
        BGR color for label background rectangles. Default is
        ``(255, 255, 255)``.
    label_opacity : float, optional
        Opacity of label backgrounds in [0, 1]. Default is 0.7.
    verbose : bool, optional
        If True, print warnings for missing or empty contours. Default
        is True.

    Raises
    ------
    ValueError
        If ``label_position`` is not one of the valid options defined in
        ``label_positions``.
    """
    if label_position not in label_positions:
        raise ValueError(
            f"Invalid label position: {label_position}. "
            f"Valid options are: {label_positions}"
        )

    font = cv2.FONT_HERSHEY_SIMPLEX

    sequential_id = 1

    for fruit_id, locule_ids in fruit_locule_map.items():

        if fruit_id >= len(contours):
            if verbose:
                print(f"Fruit ID {fruit_id} not in contours list")
            continue

        fruit_contour = contours[fruit_id]
        if fruit_contour is None or len(fruit_contour) == 0:
            if verbose:
                print(f" Empty contour for fruit {fruit_id}")
            continue

        n_locules = len(locule_ids)

        # Draw fruit outer contour
        cv2.drawContours(
            annotated_img, [fruit_contour], -1,
            pericarp_ext_color, pericarp_ext_thickness
        )

        # Draw locule contours
        for locule_id in locule_ids:
            if locule_id >= len(contours):
                if verbose:
                    print(f"Locule ID {locule_id} not in contours list")
                continue

            locule_contour = contours[locule_id]
            if locule_contour is None or len(locule_contour) == 0:
                continue

            cv2.drawContours(
                annotated_img, [locule_contour], -1,
                locule_color, locule_thickness
            )

        # Draw internal pericarp contour
        internal_per_contour = get_internal_pericarp_contour(
                locules = locule_ids,
                contours = contours,
                img_shape = annotated_img.shape[:2],
                fruit_id = fruit_id,
                dilation_factor = dilation_factor)

        if internal_per_contour is not None and len(internal_per_contour) > 0:
            cv2.drawContours(
                annotated_img, [internal_per_contour], -1,
                pericarp_int_color, pericarp_int_thickness
            )

        # Build label text
        x, y, w, h = cv2.boundingRect(fruit_contour)
        text = f"id {sequential_id}" if n_locules == 0 else f"id {sequential_id}: \n{n_locules} loc"

        (size_w, size_h), _ = cv2.getTextSize("Test", font, font_scale, font_thickness)
        single_line_height = size_h

        num_lines = text.count('\n') + 1
        total_height = (single_line_height * num_lines) + (15 * (num_lines - 1))

        text_width = max([
            cv2.getTextSize(line, font, font_scale, font_thickness)[0][0]
            for line in text.split('\n')
        ])

        # Position of the label
        img_height, img_width = annotated_img.shape[:2]

        if label_position == 'none':
            return

        if label_position == 'top':
            text_x = max(10, x)
            text_y = max(total_height + 15, y - 15)
        elif label_position == 'bottom':
            text_x = max(10, x)
            text_y = min(img_height - 15, y + h + total_height + 15)
        elif label_position == 'left':
            text_x = max(10, x - text_width - margin * 2 - 15)
            text_y = max(total_height + 15, y + h // 2)
        else:
            text_x = min(img_width - text_width - margin * 2 - 10, x + w + 15) # rigth
            text_y = max(total_height + 15, y + h // 2)

        # Clamp to image boundaries
        text_x = max(margin, min(text_x, img_width - text_width - margin * 2))
        text_y = max(total_height + margin, min(text_y, img_height - margin))

        # Draw semi-transparent background rectangle
        text_bg_layer = annotated_img.copy()
        cv2.rectangle(
            text_bg_layer,
            (text_x - margin, text_y - total_height - margin),
            (text_x + text_width + margin, text_y + margin),
            label_background_color, -1
        )
        cv2.addWeighted(
            text_bg_layer, label_opacity,
            annotated_img, 1 - label_opacity,
            0, annotated_img
        )

        # Draw each line of text
        for i, line in enumerate(text.split('\n')):
            y_offset = (
                text_y
                - (total_height - single_line_height)
                + (i * (single_line_height + 15))
            )
            cv2.putText(
                annotated_img, line, (text_x, y_offset),
                font, font_scale, text_color,
                font_thickness, cv2.LINE_AA
            )

        sequential_id += 1
