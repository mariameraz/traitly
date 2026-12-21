# traitly/fruit_phenotyping/morphology/pericarp.py
"""
Geometric measurements of fruit pericarp.
"""

from typing import Dict, Tuple, Optional, List

import cv2
import numpy as np

from ..segmentation.contours import contour_pixel_area, get_internal_pericarp_contour
from .structures import FruitData, PericarpMetricsResult
from .config import FruitConfig

def calculate_internal_cavity_area(
    inner_contour: np.ndarray,
    px_per_cm: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Calculate the total area enclosed by the internal cavity contour (internal flesh + locules).

    Parameters
    ----------
    inner_contour : np.ndarray
        Internal contour obtained using the convex hull of the
        locules or the mask dilation method.
    px_per_cm : float or None, optional
        Calibration factor expressed in pixels per centimetre.

    Returns
    -------
    tuple of float
        Internal area in cm2 and px2, respectively.

    Notes
    -----
    The enclosed area includes both the internal pericarp and the locules.
    Area is calculated by counting pixels within the contour rather than using polygon area.
    """
    if len(inner_contour) == 0:
        return np.nan, np.nan

    area_px2 = contour_pixel_area(inner_contour)

    if px_per_cm is not None and isinstance(px_per_cm, (int, float)) and px_per_cm > 0:
        area_cm2 = area_px2 / (px_per_cm ** 2)
    else:
        area_cm2 = np.nan

    return area_cm2, area_px2


def calculate_pericarp_thickness_radial(
    outer_contour: np.ndarray,
    inner_contour: np.ndarray,
    fruit_centroid: Tuple[float, float],
    img_shape: Tuple[int, int],
    num_rays: int = 180,
    px_per_cm: Optional[float] = None,
) -> Dict[str, float]:
    """
    Estimate pericarp thickness and fruit lobedness using radial ray sampling.

    Rasterizes both contours into binary masks within a local ROI and casts evenly spaced rays
    from the fruit centroid.

    The outer boundary is identified by the first foreground-to-background transition, and the
    inner boundary by the last foreground pixel. Thickness is calculated as the difference between
    these radii, while lobedness is the standard deviation of valid outer radii.

    Parameters
    ----------
    outer_contour : np.ndarray
        Processed outer fruit contour in OpenCV format, used to define
        the outer pericarp boundary.
    inner_contour : np.ndarray
        Internal pericarp contour in OpenCV format, obtained using
        either the convex hull of the locules or the mask dilation
        method (from
        :func:`~traitly.fruit_phenotyping.segmentation.contours.get_internal_pericarp_contour`).
        Used to define the inner pericarp boundary.
    fruit_centroid : tuple of float
        ``(cx, cy)`` centroid of the fruit, used as the ray origin.
    img_shape : tuple of int
        ``(height, width)`` of the full image, used to clamp the ROI
        boundaries.
    num_rays : int, optional
        Number of evenly spaced rays cast from the centroid. Higher
        values improve angular sampling resolution at the cost of
        speed. Default is 180.
    px_per_cm : float or None, optional
        Pixel-to-centimetre conversion factor. If ``None`` or invalid,
        all distance outputs are in pixels. Default is ``None``.

    Returns
    -------
    dict of {str : float}
        Dictionary with keys suffixed by the active unit (``'cm'`` or
        ``'px'``), except for the coefficient of variation:

        - ``outer_pericarp_mean_thickness_{unit}`` – mean thickness
          across valid rays.
        - ``outer_pericarp_std_thickness_{unit}`` – standard deviation
          of thickness.
        - ``'outer_pericarp_cv_thickness'`` – coefficient of variation
          as a percentage (unitless).
        - ``fruit_lobedness_{unit}`` – standard deviation of accepted
          outer radii, measuring shape irregularity.

        All values are ``NaN`` if no valid thickness measurements
        could be obtained.
    """
    # ROI computation for each fruit
    x, y, w, h = cv2.boundingRect(outer_contour)

    margin = 15
    x0 = max(0, x - margin)
    y0 = max(0, y - margin)
    x1 = min(img_shape[1], x + w + margin)
    y1 = min(img_shape[0], y + h + margin)

    roi_width = x1 - x0
    roi_height = y1 - y0

    # Vectorized contour shifting
    cx, cy = fruit_centroid
    cx_roi = cx - x0
    cy_roi = cy - y0

    # Create masks more efficiently
    mask_outer = np.zeros((roi_height, roi_width), dtype=np.uint8)
    mask_inner = np.zeros((roi_height, roi_width), dtype=np.uint8)

    # Direct contour drawing without copying if contours are read only
    cv2.drawContours(mask_outer, [outer_contour - [x0, y0]], -1, 255, -1)
    cv2.drawContours(mask_inner, [inner_contour - [x0, y0]], -1, 255, -1)

    # Pre compute all angles and trigonometric values
    angles = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)
    cos_angles = np.cos(angles)
    sin_angles = np.sin(angles)

    max_search = int(np.ceil(np.sqrt(roi_width**2 + roi_height**2)))
    r_grid = np.arange(1, max_search)

    # Pre allocate arrays
    thicknesses_px = []
    outer_distances_px = []

    # Vectorized computation for all rays
    xs_all = (cx_roi + cos_angles[:, None] * r_grid).astype(int)
    ys_all = (cy_roi + sin_angles[:, None] * r_grid).astype(int)

    # Create validity mask for all points
    valid_mask = (
        (xs_all >= 0) & (xs_all < roi_width) &
        (ys_all >= 0) & (ys_all < roi_height)
    )

    for i in range(num_rays):
        # Get valid indices for this ray
        valid = valid_mask[i]
        if not np.any(valid):
            continue

        xs_valid = xs_all[i, valid]
        ys_valid = ys_all[i, valid]
        r_valid = r_grid[valid]

        # Get values along ray
        outer_vals = mask_outer[ys_valid, xs_valid]
        inner_vals = mask_inner[ys_valid, xs_valid]

        # Find outer boundary (transition from 255 to 0)
        # Using argmax to find first 0 (faster than where)
        outer_zero_idx = np.argmax(outer_vals == 0)

        if outer_vals[outer_zero_idx] == 0 and outer_zero_idx > 0:
            outer_r = r_valid[outer_zero_idx - 1]
        elif outer_vals[0] == 0:
            continue
        else:
            # All pixels are inside, take the last valid
            outer_r = r_valid[-1]

        outer_distances_px.append(outer_r)

        # Find internal boundary (last 255 in internal mask) using the first white pixel
        # would overestimate thickness when the centroid lies inside the inner mask.
        # The last white pixel also accounts for multiple intersections in non-convex inner contours.
        inner_hits = np.flatnonzero(inner_vals == 255)

        # Use the full outer radius if there is no inner intersection
        inner_r = r_valid[inner_hits[-1]] if inner_hits.size > 0 else 0

        # Only retain positive thickness measurements
        if outer_r > inner_r:
            thicknesses_px.append(outer_r - inner_r)

    convert_cm = bool(px_per_cm and isinstance(px_per_cm, (int, float)) and px_per_cm > 0)

    prefix = 'cm' if convert_cm else 'px'

    if not thicknesses_px:
        return {
            f'outer_pericarp_mean_thickness_{prefix}': np.nan,
            f'outer_pericarp_std_thickness_{prefix}': np.nan,
            'outer_pericarp_cv_thickness': np.nan,
            f'fruit_lobedness_{prefix}': np.nan
        }

    # Feat 1. Pericarp thickness
    thicknesses_px = np.array(thicknesses_px)

    # Feat 2. Lobedness (std fruit r)
    lobedness_px = float(np.std(outer_distances_px)) if outer_distances_px else np.nan

    scale = 1.0 / px_per_cm if convert_cm else 1.0
    thicknesses = thicknesses_px * scale
    lobedness = lobedness_px * scale

    mean_val = np.mean(thicknesses)
    std_val = np.std(thicknesses)

    return {
        f'outer_pericarp_mean_thickness_{prefix}': float(mean_val),
        f'outer_pericarp_std_thickness_{prefix}': float(std_val),
        'outer_pericarp_cv_thickness': float(std_val / mean_val * 100) if mean_val > 0 else np.nan,
        f'fruit_lobedness_{prefix}': float(lobedness)
    }


#################################################################################################
# Calculate pericarp metrics
#################################################################################################

def calculate_pericarp_metrics(
    filtered_locule_ids: List[int],
    contours: List[np.ndarray],
    fruit: FruitData,
    img_shape: Tuple[int, int],
    px_per_cm: Optional[float],
    config: FruitConfig,
    unit: str,
    dilation_factor: Optional[float] = None,
) -> PericarpMetricsResult:
    """
    Calculate internal cavity area and pericarp thickness metrics
    for a single fruit.

    Obtains the internal contour using
    :func:`get_internal_pericarp_contour` and reuses it for area
    calculation and radial thickness estimation.

    Parameters
    ----------
    filtered_locule_ids : list of int
        Contour indices of locules that passed area filtering.
    contours : list of np.ndarray
        Full list of all detected contours.
    fruit : FruitData
        Fruit data containing the original and optionally transformed
        contour, centroid, and contour index.
    img_shape : tuple of int
        (height, width) of the image.
    px_per_cm : float or None
        Pixel-to-centimeter conversion factor. None means pixel units.
    config : FruitConfig
        Configuration containing the number of rays used for radial
        thickness estimation.
    unit : str
        Active measurement unit, either 'cm' or 'px'.
    dilation_factor : float or None, optional
        Factor used for the mask dilation method. If None, the
        internal contour is obtained using the convex hull of the
        filtered locules.

    Returns
    -------
    PericarpMetricsResult
        Morphological metrics and the internal contour used for
        their calculation.

    Notes
    -----
    If no internal contour can be obtained, internal cavity area
    and radial thickness metrics are returned as NaN.
    """

    # Use cm2 for area when unit is cm, px2 when unit is px
    unit_suffix = 'cm2' if unit == 'cm' else 'px2'

    # Get internal pericarp contour
    inner_contour = get_internal_pericarp_contour(
        locules=filtered_locule_ids,
        contours=contours,
        dilation_factor=dilation_factor,
        img_shape=img_shape,
        fruit_id=fruit.contour_id)

    # Skip internal measurements when no internal contour is available
    if len(inner_contour) == 0:
        return PericarpMetricsResult(
            metrics={
                f'internal_cavity_area_{unit_suffix}': np.nan,
                f'outer_pericarp_mean_thickness_{unit}': np.nan,
                f'outer_pericarp_std_thickness_{unit}': np.nan,
                'outer_pericarp_cv_thickness': np.nan,
                f'fruit_lobedness_{unit}': np.nan
            },
            inner_contour=inner_contour)

    # Internal cavity area (returns both cm2 and px2)
    inner_area_cm2, inner_area_px2 = calculate_internal_cavity_area(
        inner_contour=inner_contour, px_per_cm=px_per_cm)

    # Calculate thickness (returns dict with _cm or _px keys)
    thickness_stats = calculate_pericarp_thickness_radial(
        outer_contour=fruit.contour,
        inner_contour=inner_contour,
        fruit_centroid=fruit.centroid,
        img_shape=img_shape,
        num_rays=config.num_rays,
        px_per_cm=px_per_cm
    )

    # Select correct area values based on unit
    # For internal (inner) area
    inner_area = inner_area_cm2 if unit == 'cm' else inner_area_px2

    # Filter thickness stats to only include the active unit
    thickness_filtered = {
        k: v for k, v in thickness_stats.items()
        if unit in k or 'cv_' in k or 'relative' in k
    }

    metrics = {
        f'internal_cavity_area_{unit_suffix}': inner_area,
        **thickness_filtered
    }

    return PericarpMetricsResult(metrics=metrics, inner_contour=inner_contour)
