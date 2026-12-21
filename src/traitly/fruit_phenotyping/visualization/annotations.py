# traitly/fruit_phenotyping/visualization/annotations.py

# Standard
from typing import Tuple, List, Dict, Optional, Sequence

# Third party
import cv2
import numpy as np

# Internal
from traitly.utils.constants import label_positions
from ..morphology.config import FruitConfig
from ..morphology.structures import AxisResult, BoundingBoxResult
from ..segmentation.contours import get_internal_pericarp_contour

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
    fruit_contour: np.ndarray,
    config: FruitConfig,
    fruit_centroid: Optional[Tuple[float, float]] = None,
) -> None:
    """Draw the fruit contour and optionally its centroid in-place."""
    cv2.drawContours(img, [fruit_contour], -1, config.pericarp_ext_color, config.pericarp_ext_thickness)

    if fruit_centroid is not None:
        cx, cy = (round(v) for v in fruit_centroid)
        cv2.circle(img, (cx, cy), config.centroid_fruit_thickness, config.centroid_fruit_color, -1)

def draw_locules(
    img: np.ndarray,
    locule_contours: Sequence[np.ndarray],
    config: FruitConfig,
    locule_centroids: Optional[Sequence[Tuple[float, float]]] = None,
) -> None:
    """Draw locule contours and optionally their centroids in-place."""
    # Draw the original contours
    for contour in locule_contours:
        if len(contour) > 0:
            cv2.drawContours(img, [contour], -1, config.locule_color, config.locule_thickness)

    # Draw centroids
    if locule_centroids is not None:
        for cx, cy in locule_centroids:
            cv2.circle(img, (int(cx), int(cy)), config.centroid_locule_thickness, config.centroid_locule_color, -1)

def draw_internal_pericarp(
    img: np.ndarray,
    inner_contour: Optional[np.ndarray],
    contour_color: Tuple[int, int, int] = (0, 240, 240),
    contour_thickness: int = 2,
) -> None:
    """Draw the internal pericarp contour on an image in-place."""
    if inner_contour is None or len(inner_contour) == 0:
        return
    cv2.drawContours(img, [inner_contour], -1, contour_color, contour_thickness)


def draw_fruit_label(
    img: np.ndarray,
    fruit_contour: np.ndarray,
    sequential_id: int,
    config: FruitConfig,
    n_locules: int = 0,
) -> None:
    """
    Draw a fruit identification label with a semi-transparent background.

    Label placement is based on the non-rotated bounding box of the fruit.
    Only the label ROI is modified when blending the background, avoiding
    a full-image copy for each fruit.
    """
    if config.label_position == 'none':
        return # fast skip

    if not 0 <= config.label_opacity <= 1:
        raise ValueError("label_opacity must be between 0 and 1")

    x, y, w, h = cv2.boundingRect(fruit_contour) # Not rotated; needed to orientate the label around the fruit
    img_height, img_width = img.shape[:2]

    text = f"id {sequential_id}" if n_locules == 0 else f"id {sequential_id}: \n{n_locules} loc"
    lines = text.split('\n')
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Calculate the text dimensions
    sizes = [cv2.getTextSize(line, font, config.font_scale, config.font_thickness) for line in lines]

    text_width = max(size[0][0] for size in sizes)
    line_height = max(size[0][1] for size in sizes)
    baseline = max(size[1] for size in sizes)
    total_height = line_height * len(lines) + config.line_spacing * (len(lines) - 1)

    padding = config.padding
    label_width = text_width + 2 * padding
    label_height = total_height + baseline + 2 * padding

    # Calculate the position based on label_position using the info from the bounding box
    if config.label_position == 'bottom':
        label_x = x - padding
        label_y = y + h
    elif config.label_position == 'left':
        label_x = x - label_width - 15
        label_y = y + (h - label_height) // 2
    elif config.label_position == 'right':
        label_x = x + w + 15
        label_y = y + (h - label_height) // 2
    else:
        label_x = x - padding
        label_y = y - label_height

    # Clamp to image boundaries
    label_x = max(0, min(label_x, img_width - label_width))
    label_y = max(0, min(label_y, img_height - label_height))

    x1, y1 = label_x, label_y
    x2 = min(label_x + label_width, img_width)
    y2 = min(label_y + label_height, img_height)

    # Draw background using only the label ROI
    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]
        bg = np.full_like(roi, config.label_background_color)
        cv2.addWeighted(bg, config.label_opacity, roi, 1 - config.label_opacity, 0, dst=roi)

    # Draw text
    text_x = label_x + padding
    text_y = label_y + padding + line_height

    for i, line in enumerate(lines):
        y_offset = text_y + i * (line_height + config.line_spacing)
        cv2.putText(img, line, (text_x, y_offset), font, config.font_scale, config.text_color, config.font_thickness, cv2.LINE_AA)

# Central function
def annotate_fruit(
    img: np.ndarray,
    fruit_contour: np.ndarray,
    sequential_id: int,
    config: FruitConfig,
    *,
    fruit_centroid: Optional[Tuple[float, float]] = None,
    locule_contours: Optional[Sequence[np.ndarray]] = None,
    locule_centroids: Optional[Sequence[Tuple[float, float]]] = None,
    inner_contour: Optional[np.ndarray] = None,
    axes: Optional[AxisResult] = None,
    bounding_box: Optional[BoundingBoxResult] = None,
    pericarp_int_color: Tuple[int, int, int] = (0, 240, 240),
    pericarp_int_thickness: int = 2,
) -> None:
    """
    Annotate a single fruit in-place using previously available geometry.

    Only the fruit contour and identification label are required.
    Additional geometric elements are drawn when provided.
    """
    draw_fruit(img, fruit_contour, config, fruit_centroid)

    if axes is not None:
        draw_axes(img, axes)

    if bounding_box is not None:
        draw_rotated_box(img, bounding_box)

    if locule_contours is not None:
        draw_locules(img, locule_contours, config, locule_centroids)

    if inner_contour is not None:
        draw_internal_pericarp(img, inner_contour, pericarp_int_color, pericarp_int_thickness)

    n_locules = len(locule_contours) if locule_contours is not None else 0

    draw_fruit_label(img, fruit_contour, sequential_id, config, n_locules)


def annotate_all_fruits(
    fruit_locule_map: Dict[int, List[int]],
    contours: List[np.ndarray],
    annotated_img: np.ndarray,
    config: FruitConfig,
    pericarp_int_color: Tuple[int, int, int] = (255, 255, 0),
    pericarp_int_thickness: int = 2,
    verbose: bool = True,
    dilation_factor: Optional[float] = None,
    img_shape: Optional[Tuple[int, int]] = None,
    inner_contours: Optional[Dict[int, Optional[np.ndarray]]] = None,
) -> None:
    """
    Annotate all detected fruits using their original segmentation contours.

    Used for detection previews and independent color analysis.
    The internal contour is obtained using either the convex hull
    of the locules or the mask dilation method.

    All drawing operations are delegated to annotate_fruit.
    """
    if config.label_position not in label_positions:
        raise ValueError(
            f"Invalid label position: {config.label_position}. "
            f"Valid options are: {label_positions}")

    if img_shape is None:
        img_shape = annotated_img.shape[:2]

    for sequential_id, (fruit_id, locule_ids) in enumerate(fruit_locule_map.items(), start=1):
        if not 0 <= fruit_id < len(contours):
            if verbose:
                print(f"Fruit ID {fruit_id} not in contours list")
            continue

        fruit_contour = contours[fruit_id]
        if fruit_contour is None or len(fruit_contour) == 0:
            if verbose:
                print(f"Empty contour for fruit {fruit_id}")
            continue

        # Collect valid locule contours
        valid_locule_ids = []
        for locule_id in locule_ids:
            if not 0 <= locule_id < len(contours):
                if verbose:
                    print(f"Locule ID {locule_id} not in contours list")
                continue

            locule_contour = contours[locule_id]
            if locule_contour is not None and len(locule_contour) > 0:
                valid_locule_ids.append(locule_id)

        locule_contours = [contours[i] for i in valid_locule_ids]

        # Obtain the internal contour only when locules are available
        inner_contour = None
        if valid_locule_ids:
            # Reuse previously calculated internal cavity contour
            if inner_contours is not None and fruit_id in inner_contours:
                inner_contour = inner_contours[fruit_id]

            elif locule_ids:
                # Calculate only when the contour is not already available
                inner_contour = get_internal_pericarp_contour(locule_ids, contours, fruit_id=fruit_id,
                    img_shape=annotated_img.shape[:2], dilation_factor=dilation_factor)
            else:
                inner_contour = None

        annotate_fruit(
            img=annotated_img,
            fruit_contour=fruit_contour,
            sequential_id=sequential_id,
            config=config,
            locule_contours=locule_contours,
            inner_contour=inner_contour,
            pericarp_int_color=pericarp_int_color,
            pericarp_int_thickness=pericarp_int_thickness)
