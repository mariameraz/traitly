from typing import List, Optional, Tuple

import numpy as np

from .config import MorphologyConfig
from .structures import FruitData, FruitMetricsResult
from .geometry import (
    get_fruit_morphology,
    compute_axes,
    compute_rotated_box,
)

from ..segmentation.contours import transform_contour


def prepare_fruit_data(
    fruit_id: int,
    contours: List[np.ndarray],
    fruit_centroids: List[Optional[Tuple[float, float]]],
    config: MorphologyConfig,
) -> Optional[FruitData]:
    """
    Prepare original and optionally transformed contour data for a single fruit.

    Returns None if the fruit centroid could not be calculated.
    """
    # Validate fruit contour index
    if not 0 <= fruit_id < len(contours):
        raise IndexError(
            f"fruit_id {fruit_id} out of range [0, {len(contours)-1}]")

    fruit_centroid = fruit_centroids[fruit_id]

    # Skip fruits without a valid centroid
    if fruit_centroid is None:
        return None

    original_contour = contours[fruit_id]
    transformed_contour = None

    # Apply contour transformation but only when requested
    if config.contour_mode != 'raw':
        transformed_contour = transform_contour(
            contour=original_contour,
            contour_mode=config.contour_mode,
            epsilon=config.epsilon)

    return FruitData(
        contour_id=fruit_id,
        original_contour=original_contour,
        transformed_contour=transformed_contour,
        centroid=fruit_centroid)


def calculate_fruit_metrics(
    fruit: FruitData,
    px_per_cm: Optional[float],
    unit: str,
    config: MorphologyConfig,
) -> FruitMetricsResult:
    """
    Calculate morphological metrics and geometric data for a fruit.
    """

    # Calculate morphological traits
    morphology = get_fruit_morphology(
        contour=fruit.original_contour,
        px_per_cm=px_per_cm,
        contour_mode=config.contour_mode,
        epsilon=config.epsilon,
        transformed_contour=fruit.transformed_contour)

    # Calculate axes
    axes = compute_axes(
        fruit.contour,
        px_per_cm=px_per_cm)

    # Calculate rotated bounding box
    bounding_box = compute_rotated_box(
        fruit.contour,
        px_per_cm=px_per_cm)

    # Select values based on unit
    if unit == 'cm':
        major_val = axes.major_cm
        minor_val = axes.minor_cm
        box_len_val = bounding_box.length_cm
        box_wid_val = bounding_box.width_cm
    else:
        major_val = axes.major_px
        minor_val = axes.minor_px
        box_len_val = bounding_box.length_px
        box_wid_val = bounding_box.width_px

    # Calculate aspect ratio
    aspect_ratio = (
        float(box_wid_val / box_len_val)
        if box_len_val > 0
        else np.nan)

    # Filter morphology to include only the active unit
    filtered_metrics = {
        k: v for k, v in morphology.items()
        if (
            k.endswith(f'_{unit}')
            or k.endswith(f'_{unit}2')
        ) or not (
            k.endswith('_cm')
            or k.endswith('_cm2')
            or k.endswith('_px')
            or k.endswith('_px2')
        )
    }

    # Calculate compactness
    unit_suffix = 'cm2' if unit == 'cm' else 'px2'

    # Calculate compactness
    fruit_area = filtered_metrics.get(f'fruit_area_{unit_suffix}', 0)
    compactness = (fruit_area / (box_len_val * box_wid_val) if box_len_val > 0 and box_wid_val > 0 else np.nan)

    # unit -> cm2/cm or px2/px
    metrics = {
        **filtered_metrics,
        f'fruit_major_axis_{unit}': major_val,
        f'fruit_minor_axis_{unit}': minor_val,
        f'fruit_box_length_{unit}': box_len_val,
        f'fruit_box_width_{unit}': box_wid_val,
        'fruit_aspect_ratio': aspect_ratio,
        'fruit_compactness': compactness,
    }

    return FruitMetricsResult(
        metrics=metrics,
        axes=axes,
        bounding_box=bounding_box)
