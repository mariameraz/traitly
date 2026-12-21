# traitly/fruit_phenotyping/morphology/locules.py

"""
Geometric measurements of fruit locules.
"""

from typing import List, Tuple, Optional, Dict
import math

import cv2
import numpy as np

from .structures import LoculeData, LoculeMetricsResult
from .config import FruitConfig
from ..segmentation.contours import locule_pixel_area

def precalculate_locules_data(
    contours: List[np.ndarray],
    locules: List[int],
    fruit_centroid: Tuple[float, float],
    mask: Optional[np.ndarray] = None,
) -> List[Dict]:
    """
    Precalculate geometric properties for a set of locule contours.

    For each locule index in ``locules``, calcculates area, perimeter,
    centroid, polar coordinates relative to ``fruit_centroid``, and
    circularity using ``cv2.moments`` and ``cv2.arcLength``. Contours
    with zero area (``m00 = 0``) are silently skipped.

    Parameters
    ----------
    contours : list of np.ndarray
        Full list of all detected contours in OpenCV format.
    locules : list of int
        Indices into ``contours`` identifying the locule contours to
        process.
    fruit_centroid : tuple of float
        ``(cx, cy)`` centroid of the parent fruit, used as the origin
        for polar coordinate computation.
    mask : np.ndarray or None, optional
        Binary mask with locules as holes (0). If given, locule areas are
        exact pixel counts; otherwise the polygon area (Green) is used.

    Returns
    -------
    list of dict
        One dictionary per valid locule, with keys:

        - ``'contour_id'`` (int) – index into ``contours``.
        - ``'centroid'`` (tuple of int) – ``(cx, cy)`` of the locule.
        - ``'area'`` (float) – contour area in pixels².
        - ``'perimeter'`` (float) – contour perimeter in pixels.
        - ``'contour'`` (np.ndarray) – original contour points.
        - ``'polar_coord'`` (tuple of float) – ``(angle_rad, radius_px)``
          relative to ``fruit_centroid``, angle in [0, 2π).
        - ``'circularity'`` (float) – ``4π·area / perimeter²`` in [0, 1],
          or ``NaN`` if perimeter is zero.
    """
    locules_data = []
    cx_ref, cy_ref = fruit_centroid

    for locule in locules:
        contour = contours[locule]
        M = cv2.moments(contour)

        if M["m00"] == 0:
            continue
        # centroids
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        area_poly = M['m00'] # from the contour (Green's theorem)
        area = locule_pixel_area(contour, mask) if mask is not None else area_poly

        perimeter = cv2.arcLength(contour, True)

        dx, dy = cx - cx_ref, cy - cy_ref
        angle = math.atan2(dy, dx) % (2 * np.pi)
        radius = math.hypot(dx, dy)

        if perimeter > 0:
            circularity = (4 * np.pi * area_poly) / (perimeter ** 2) # using area from polygon
        else:
            circularity = np.nan

        locules_data.append(
            LoculeData(
                contour_id=locule,
                centroid=(cx, cy),
                area=area, #px (pixel count if mask provided)
                perimeter=perimeter, #px
                contour=contour,
                polar_coord=(angle, radius),
                circularity=circularity,
            )
        )


    return locules_data


def calculate_locule_statistics(
    locules_data: List[LoculeData],
    px_per_cm: Optional[float],
    unit: str,
) -> Dict[str, float]:
    """
    Calculate area and circularity statistics for a set of locules.

    Parameters
    ----------
    locules_data : list of dict
        Per-locule data dicts as returned by :func:`precalculate_locules_data`,
        each containing at minimum ``'area'`` (float, pixels²) and
        ``'circularity'`` (float) keys.
    px_per_cm : float or None
        Pixel-to-centimeter conversion factor used to convert pixel² areas
        to cm² when ``unit='cm'``. ``None`` means no conversion is applied.
    unit : str
        Active measurement unit, either ``'cm'`` or ``'px'``. Controls
        the suffix of returned area keys and whether unit conversion is
        applied.

    Returns
    -------
    dict of {str : float}
        Statistics dictionary with keys:

        - ``locules_mean_area_{unit_suffix}``
        - ``locules_std_area_{unit_suffix}``
        - ``locules_cv_area``
        - ``locules_mean_circularity``
        - ``locules_std_circularity``
        - ``locules_cv_circularity``

        All values are ``NaN`` if ``locules_data`` is empty.
    """
    # Use cm2 for areas when unit is cm, px when unit is px
    unit_suffix = 'cm2' if unit == 'cm' else 'px2'

    if not locules_data:
        return {
            f'locules_total_area_{unit_suffix}': np.nan,
            f'locules_mean_area_{unit_suffix}': np.nan,
            f'locules_std_area_{unit_suffix}': np.nan,
            'locules_cv_area': np.nan,
            'locules_mean_circularity': np.nan,
            'locules_std_circularity': np.nan,
            'locules_cv_circularity': np.nan
        }

    # Extract precalculated locule areas
    areas = np.array([d.area for d in locules_data]) # Get ALL the areas for a single fruit

    # Convert to cm2 if unit is cm
    if unit == 'cm' and px_per_cm is not None and px_per_cm > 0:
        inv = 1.0 / (px_per_cm * px_per_cm)
        areas = areas * inv

    circularities = np.array([d.circularity for d in locules_data])

    # Calculate area statistics
    mean_area = float(areas.mean())
    std_area = float(areas.std())
    cv_area = float(std_area / mean_area * 100) if mean_area > 0 else np.nan

    # Calculate circularity statistics
    mean_circ = float(circularities.mean())
    std_circ = float(circularities.std())
    cv_circ = float(std_circ / mean_circ * 100) if mean_circ > 0 else np.nan

    return {
        f'locules_total_area_{unit_suffix}': float(areas.sum()),
        f'locules_mean_area_{unit_suffix}': mean_area,
        f'locules_std_area_{unit_suffix}': std_area,
        'locules_cv_area': cv_area,
        'locules_mean_circularity': mean_circ,
        'locules_std_circularity': std_circ,
        'locules_cv_circularity': cv_circ
    }


def process_locules(
    locules: List[int],
    contours: List[np.ndarray],
    fruit_centroid: Tuple[float, float],
    px_per_cm: Optional[float],
    config: FruitConfig,
    unit: str,
    locule_mask: Optional[np.ndarray] = None,
) -> LoculeMetricsResult:
    """
    Calculate locule geometry, filter locules by area and compute
    morphological statistics.

    Parameters
    ----------
    locules : list of int
        Original contour indices of the fruit locules.
    contours : list of np.ndarray
        All detected contours.
    fruit_centroid : tuple of float
        Fruit centroid used as the reference for polar coordinates.
    px_per_cm : float or None
        Pixel-to-centimeter conversion factor.
    config : FruitConfig
        Configuration containing locule area thresholds.
    unit : str
        Active measurement unit, either ``'cm'`` or ``'px'``.
    locule_mask : np.ndarray or None, optional
        Binary mask used to calculate locule areas by pixel count.

    Returns
    -------
    LoculeMetricsResult
        Filtered locule data and morphological statistics.
    """
    # Precalculate locule data
    locules_data = precalculate_locules_data(
        contours=contours,
        locules=locules,
        fruit_centroid=fruit_centroid,
        mask=locule_mask)

    # Filter by area
    if config.max_locule_area is None:
        filtered_data = [
            d for d in locules_data
            if d.area >= config.min_locule_area]
    else:
        filtered_data = [
            d for d in locules_data
            if config.min_locule_area <= d.area <= config.max_locule_area]

    # Calculate statistics in correct unit
    stats = calculate_locule_statistics(filtered_data, px_per_cm, unit)

    return LoculeMetricsResult(data=filtered_data, metrics=stats)
