# traitly/fruit_phenotyping/morphology/locules.py

"""
Geometric measurements of fruit locules.
"""

from typing import List, Tuple, Optional, Dict
import math

import cv2
import numpy as np

from .structures import LoculeData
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
