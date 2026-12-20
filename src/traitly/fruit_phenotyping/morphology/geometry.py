# traitly/fruit_phenotyping/morphology/geometry.py
"""
Geometric shape descriptors for fruit phenotyping pipelines.

Provides functions to compute axes, rotated bounding boxes, and
area- and perimeter-based morphological metrics from fruit contours.

All functions support dual-unit output (pixels and centimetres) via
``px_per_cm``; when ``None`` or invalid, centimetre values are ``NaN``.
"""
# ============================================================================
# STANDARD LIBRARY
# ============================================================================
from typing import Tuple, Optional, List

# ============================================================================
# THIRD-PARTY LIBRARIES
# ============================================================================
import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform

# ============================================================================
# INTERNAL IMPORTS
# ===========================================================================
from ..segmentation.contours import get_fruit_contour, contour_pixel_area

#################################################################################################
# Calculate minor axis (fruit width/length approximation)
#################################################################################################
def calculate_axes(
    fruit_contour: np.ndarray,
    px_per_cm: Optional[float] = None,
    img: Optional[np.ndarray] = None,
    draw_axes: bool = False,
    major_axis_color: Tuple[int, int, int] = (0, 159, 230), # orange
    minor_axis_color: Tuple[int, int, int] = (233, 180, 86), # blue
    axis_thickness: int = 2,
) -> Tuple[float, float, float, float]:
    """
    Major axis: longest segment between two contour points.
    Minor axis: longest chord perpendicular to the major axis,
    computed exactly on the contour polygon.

    Parameters
    ----------
    fruit_contour : np.ndarray
        Contour points of shape ``(N, 1, 2)`` or ``(N, 2)``, as returned
        by ``cv2.findContours`` or :func:`get_fruit_contour`.
    px_per_cm : float or None, optional
        Pixel-to-centimeter conversion factor. If ``None`` or invalid,
        cm values are returned as ``NaN``. Default is ``None``.
    img : np.ndarray or None, optional
        BGR image modified in-place with axis lines when ``draw_axes=True``.
        Default is ``None``.
    draw_axes : bool, optional
        Whether to draw the major and minor axes onto ``img``. Default
        is ``False``.
    major_axis_color : tuple of int, optional
        BGR color for the major axis line. Default is orange ``(0,159,230)``.
    minor_axis_color : tuple of int, optional
        BGR color for the minor axis line. Default is blue ``(233, 180, 86)``.
    axis_thickness : int, optional
        Line thickness in pixels for both axis lines. Default is 2.
    Returns (major_cm, minor_cm, major_px, minor_px).
    """
    # Use original fruit contour
    pts = fruit_contour.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    if n < 2:
        return np.nan, np.nan, np.nan, np.nan

    # Obtain the longest distance betwen all pair of the contour points (major axis)
    d = pdist(pts)
    kmax = d.argmax()
    major_px = d[kmax]
    if major_px < 1e-10:
        return np.nan, np.nan, np.nan, np.nan
    row_starts = np.concatenate(([0], np.cumsum(np.arange(n - 1, 0, -1))))
    i = int(np.searchsorted(row_starts, kmax, side="right") - 1)
    j = int(i + 1 + kmax - row_starts[i])

    # Coordinates along (t) and across (s) the major axis
    # u: unit vector along the major axis
    # v: unit vector perpendicular to major axis
    # t: coords of each point along major axis
    # s: coords of each point across the major axis
    u = (pts[j] - pts[i]) / major_px
    v = np.array([-u[1], u[0]])
    rel = pts - pts[i]
    t, s = rel @ u, rel @ v

    # Cut the polygon at the t of every vertex and find where each cut hits each edge
    t1, s1 = np.roll(t, -1), np.roll(s, -1)
    dt = t1 - t
    slope = np.divide(s1 - s, dt, out=np.zeros_like(dt), where=dt != 0)
    t_lo, t_hi = np.minimum(t, t1), np.maximum(t, t1)
    tk = t[:, None]
    hit = (tk >= t_lo) & (tk <= t_hi) # (N, N)
    s_cut = s + (tk - t) * slope # (N, N)

    s_hi = np.where(hit, s_cut, -np.inf).max(axis=1)
    s_lo = np.where(hit, s_cut, np.inf).min(axis=1)
    k = np.argmax(s_hi - s_lo)
    minor_px = s_hi[k] - s_lo[k]

    if draw_axes and img is not None:
        def line(a, b, color):
            cv2.line(img, tuple(map(int, np.round(a))), tuple(map(int, np.round(b))),
                     color, axis_thickness)
        base = pts[i] + t[k] * u
        line(pts[i], pts[j], major_axis_color)
        line(base + s_hi[k] * v, base + s_lo[k] * v, minor_axis_color)

    valid = isinstance(px_per_cm, (int, float)) and px_per_cm > 0
    scale = 1.0 / px_per_cm if valid else np.nan
    return major_px * scale, minor_px * scale, major_px, minor_px

#################################################################################################
# Determine rotated bounding box around fruits
#################################################################################################

def rotate_box(
    contour: np.ndarray,
    px_per_cm: Optional[float] = None,
    img: Optional[np.ndarray] = None,
    draw_box: bool = False,
    box_color: Tuple[int, int, int] = (255, 180, 0),
    box_thickness: int = 3,
) -> Tuple[float, float, float, float]:
    """
    Calculate the minimum-area rotated bounding box of a contour.

    Wraps ``cv2.minAreaRect`` and ``cv2.boxPoints`` to compute the tightest
    axis-independent rectangle enclosing ``contour``. The longer side is
    always assigned as the length and the shorter side as the width,
    regardless of orientation. The box is optionally drawn onto ``img``
    in-place via ``cv2.drawContours``.

    Parameters
    ----------
    contour : np.ndarray
        Contour of the object (e.g., fruit) as returned by
        ``cv2.findContours``.
    px_per_cm : float or None, optional
        Pixel-to-centimeter conversion factor. If ``None`` or invalid,
        cm values are returned as ``NaN``. Default is ``None``.
    img : np.ndarray or None, optional
        BGR image modified in-place with the bounding box when
        ``draw_box=True``. Default is ``None``.
    draw_box : bool, optional
        Whether to draw the rotated bounding box onto ``img``. Raises
        ``ValueError`` if ``True`` and ``img`` is ``None``.
        Default is ``False``.
    box_color : tuple of int, optional
        BGR color for the bounding box lines. Default is ``(255, 180, 0)``.
    box_thickness : int, optional
        Line thickness in pixels for the bounding box. Default is 3.

    Returns
    -------
    tuple of float
        ``(box_length_cm, box_width_cm, box_length_px, box_width_px)`` where:

        - ``box_length_cm`` – longer side in centimetres, or ``NaN`` if
          ``px_per_cm`` is ``None`` or invalid.
        - ``box_width_cm`` – shorter side in centimetres, or ``NaN`` if
          ``px_per_cm`` is ``None`` or invalid.
        - ``box_length_px`` – longer side in pixels.
        - ``box_width_px`` – shorter side in pixels.

    Raises
    ------
    ValueError
        If ``draw_box=True`` and ``img`` is ``None``.

    Notes
    -----
    The bounding box is rotation-invariant: it is fitted to the contour's
    orientation, not to the image axes.
    """

    if draw_box and img is None:
        raise ValueError("img must be provided when draw_box=True")

    # Compute the smallest rotated rectangle that encloses the contour (fruit)
    rotated_rect = cv2.minAreaRect(contour)

    # Obtain the width and height in pixels of the computed rectangle
    (center, (width_px, height_px), angle) = rotated_rect

    # Convert the rotated box into its 4 corner points
    box_points = cv2.boxPoints(rotated_rect)
    box_points = box_points.astype(int)

    # Determine the length (maximum value) and width (minimum value)
    box_length_px = max(width_px, height_px)
    box_width_px = min(width_px, height_px)

    if px_per_cm is not None and isinstance(px_per_cm, (int, float)) and px_per_cm > 0:
        inv_px_per_cm = 1.0 / px_per_cm
        box_length_cm = box_length_px * inv_px_per_cm
        box_width_cm = box_width_px * inv_px_per_cm
    else:
        box_length_cm = np.nan
        box_width_cm = np.nan

    if draw_box:
        # Draw the rotated box on the image as a light blue rectangle
        cv2.drawContours(img, [box_points], 0, box_color, box_thickness)

    return box_length_cm, box_width_cm, box_length_px, box_width_px


def get_fruit_morphology(
    contour: np.ndarray,
    px_per_cm: Optional[float] = None,
    contour_mode: str = 'raw',
    epsilon: float = 0.002,
) -> dict:
    """
    Calculate comprehensive morphological metrics for a fruit contour.

    Applies an optional contour transformation via :func:`get_fruit_contour`
    (modes ``'hull'``, ``'approx'``, ``'ellipse'``, ``'circle'``), then
    computes area and perimeter with ``cv2.contourArea`` and
    ``cv2.arcLength``. Shape descriptors (circularity, solidity, convexity)
    are derived from the transformed contour and its convex hull.
    When ``contour_mode='hull'``, the hull is reused directly to avoid
    redundant computation.

    Parameters
    ----------
    contour : np.ndarray
        Fruit contour points as returned by ``cv2.findContours``.
        Must contain at least 3 points; shorter contours return all
        ``NaN``.
    px_per_cm : float or None, optional
        Pixel-to-centimeter conversion factor. If ``None`` or invalid,
        all dimensional outputs are in pixels. Default is ``None``.
    contour_mode : str, optional
        Contour transformation applied before metric computation,
        forwarded to :func:`get_fruit_contour`. One of:

        - ``'raw'`` – no transformation (default).
        - ``'hull'`` – convex hull.
        - ``'approx'`` – Douglas-Peucker polygon approximation.
        - ``'ellipse'`` – fitted ellipse.
        - ``'circle'`` – fitted minimum enclosing circle.

    epsilon : float, optional
        Approximation factor forwarded to :func:`get_fruit_contour` when
        ``contour_mode='approx'``. Ignored for other modes. Default is
        0.002.

    Returns
    -------
    dict of {str : float}
        Dictionary with keys suffixed by the active unit:

        - ``fruit_area_{unit}2`` – contour area in cm² or px².
        - ``fruit_perimeter_{unit}`` – contour perimeter in cm or px.
        - ``'fruit_circularity'`` – ``4π·area / perimeter²``, unitless.
        - ``'fruit_solidity'`` – contour area divided by convex hull area,
          unitless.
        - ``'fruit_convexity'`` – hull perimeter divided by contour
          perimeter, unitless.

        All values are ``NaN`` for degenerate contours (fewer than 3
        points, zero area, or zero perimeter).
    """
    # Determine unit
    has_calibration = px_per_cm is not None and isinstance(px_per_cm, (int, float)) and px_per_cm > 0
    unit = 'cm' if has_calibration else 'px'
    unit_area = 'cm2' if has_calibration else 'px2'

    # Early exit for invalid contours
    if len(contour) < 3:
        return {
            f'fruit_area_{unit_area}': np.nan,
            f'fruit_perimeter_{unit}': np.nan,
            'fruit_circularity': np.nan,
            'fruit_solidity': np.nan,
            'fruit_convexity': np.nan
        }

    if contour_mode == 'raw':
        transformed_contour = contour
    else:
        # Apply contour transformation according to specified mode
        transformed_contour = get_fruit_contour(
            contours=[contour],  # Pass as list with single element
            fruit_id=0, # Index 0 since there's only one contour
            contour_mode=contour_mode,
        epsilon=epsilon
        )

    # Early exit after transformation
    if len(transformed_contour) < 3:
        return {
            f'fruit_area_{unit_area}': np.nan,
            f'fruit_perimeter_{unit}': np.nan,
            'fruit_circularity': np.nan,
            'fruit_solidity': np.nan,
            'fruit_convexity': np.nan
        }

    # Calculate area and perimeter on transformed contour
    area_px = contour_pixel_area(transformed_contour) # pixel count
    area_poly = cv2.contourArea(transformed_contour) # for circularity calculation
    perimeter_px = cv2.arcLength(transformed_contour, True)

    # Single validation check
    if area_px <= 0 or perimeter_px <= 0:
        return {
            f'fruit_area_{unit_area}': np.nan,
            f'fruit_perimeter_{unit}': np.nan,
            'fruit_circularity': np.nan,
            'fruit_solidity': np.nan,
            'fruit_convexity': np.nan
        }

    if has_calibration:
        inv_px_per_cm = 1.0 / px_per_cm
        inv_px_per_cm_sq = inv_px_per_cm * inv_px_per_cm
        area_val = area_px * inv_px_per_cm_sq
        perimeter_val = perimeter_px * inv_px_per_cm
    else:
        area_val = area_px
        perimeter_val = perimeter_px

    # Calculate shape metrics using transformed contour
    circularity = (4 * np.pi * area_poly) / (perimeter_px ** 2) if perimeter_px > 0 else np.nan

    # Reuse hull if contour_mode is 'hull'
    if contour_mode == 'hull':
        hull = transformed_contour  # Already is the convex hull
        hull_area_px = area_px  # Area is already the hull area
        hull_perimeter_px = perimeter_px  # Perimeter is already the hull perimeter
    else:
        hull = cv2.convexHull(transformed_contour)
        hull_perimeter_px = cv2.arcLength(hull, True)
        hull_area_px = cv2.contourArea(hull)

    # Solidity and convexity are always against the RAW contour, independent of contour_mode
    # Otherwise, we always have 1 for both (hull vs hull)
    raw_hull = cv2.convexHull(contour)
    raw_area_px = contour_pixel_area(contour)
    raw_hull_area_px = contour_pixel_area(raw_hull)
    raw_perimeter_px = cv2.arcLength(contour, True)

    solidity = raw_area_px / raw_hull_area_px if raw_hull_area_px > 0 else np.nan
    convexity = (cv2.arcLength(raw_hull, True) / raw_perimeter_px
                    if raw_perimeter_px > 0 else np.nan)

    #solidity = area_px / hull_area_px if hull_area_px > 0 else np.nan

    # Convexity
    #convexity = hull_perimeter_px / perimeter_px if perimeter_px > 0 else np.nan

    return {
        f'fruit_area_{unit_area}': float(area_val),
        f'fruit_perimeter_{unit}': float(perimeter_val),
        'fruit_circularity': float(circularity),
        'fruit_solidity': float(solidity),
        'fruit_convexity': float(convexity)
    }


def calculate_fruit_centroids(
    contours: List[np.ndarray],
    mask: Optional[np.ndarray] = None,
    fruit_ids: Optional[List[int]] = None,
) -> List[Optional[Tuple[float, float]]]:
    n = len(contours)
    centroids = [None] * n
    ids = range(n) if fruit_ids is None else fruit_ids

    for i in ids:
        cnt = contours[i]

        if mask is None:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                centroids[i] = (M["m10"] / M["m00"], M["m01"] / M["m00"])
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        inside = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(inside, [cnt - [x, y]], -1, 255, -1)
        roi = cv2.bitwise_and(mask[y:y + h, x:x + w], inside)
        M = cv2.moments(roi, binaryImage=True)

        if M["m00"] != 0:
            centroids[i] = (x + M["m10"] / M["m00"], y + M["m01"] / M["m00"])
        else: # fallback: contour moments
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                centroids[i] = (M["m10"] / M["m00"], M["m01"] / M["m00"])
    return centroids
