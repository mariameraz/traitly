# traitly/fruit_phenotyping/morphology/geometry.py
"""
Geometric shape descriptors for fruit phenotyping pipelines.

Provides functions to compute axes, rotated bounding boxes, and
area- and perimeter-based morphological metrics from fruit contours.

All functions support dual-unit output (pixels and centimetres) via
``px_per_cm``; when ``None`` or invalid, centimetre values are ``NaN``.
"""
#Standard
from typing import Tuple, Optional, List

# Third party
import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform

# Internal
from ..segmentation.contours import transform_contour, contour_pixel_area
from .structures import AxisResult, BoundingBoxResult

def compute_axes(
    fruit_contour: np.ndarray,
    px_per_cm: Optional[float] = None,
) -> AxisResult:
    """
    Calculate the major and minor axes of a fruit contour.

    The major axis is the longest segment between two contour
    points. The minor axis is the longest chord perpendicular
    to the major axis.

    Returns
    -------
    AxisResult
        Axis lengths in centimeters and pixels, together with
        the endpoint coordinates of both axes.
    """
    # Use original fruit contour
    pts = fruit_contour.reshape(-1, 2).astype(np.float64)
    n = len(pts)

    if n < 2:
        return AxisResult(np.nan, np.nan, np.nan, np.nan)

    # Obtain the longest distance between all pairs of contour points
    d = pdist(pts)
    kmax = d.argmax()
    major_px = d[kmax]

    if major_px < 1e-10:
        return AxisResult(np.nan, np.nan, np.nan, np.nan)

    row_starts = np.concatenate(
        ([0], np.cumsum(np.arange(n - 1, 0, -1)))
    )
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

    # Cut the polygon at the t of every vertex
    t1, s1 = np.roll(t, -1), np.roll(s, -1)
    dt = t1 - t
    slope = np.divide(
        s1 - s, dt,
        out=np.zeros_like(dt),
        where=dt != 0,
    )

    t_lo, t_hi = np.minimum(t, t1), np.maximum(t, t1)
    tk = t[:, None]
    hit = (tk >= t_lo) & (tk <= t_hi)
    s_cut = s + (tk - t) * slope

    s_hi = np.where(hit, s_cut, -np.inf).max(axis=1)
    s_lo = np.where(hit, s_cut, np.inf).min(axis=1)
    k = np.argmax(s_hi - s_lo)
    minor_px = s_hi[k] - s_lo[k]

    # Axis endpoints
    base = pts[i] + t[k] * u

    major_points = (pts[i].copy(), pts[j].copy())
    minor_points = (
        base + s_hi[k] * v,
        base + s_lo[k] * v,
    )

    # Pixel to centimeter conversion
    valid = isinstance(px_per_cm, (int, float)) and px_per_cm > 0
    scale = 1.0 / px_per_cm if valid else np.nan

    return AxisResult(
        major_cm=major_px * scale,
        minor_cm=minor_px * scale,
        major_px=major_px,
        minor_px=minor_px,
        major_points=major_points,
        minor_points=minor_points,
    )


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
    Calculate major and minor axis lengths and optionally
    draw them on an image.
    """
    axes = compute_axes(fruit_contour, px_per_cm)

    if draw_axes and img is not None:
        from ..visualization.annotations import draw_axes as annotate_axes

        annotate_axes(
            img=img,
            axes=axes,
            major_axis_color=major_axis_color,
            minor_axis_color=minor_axis_color,
            axis_thickness=axis_thickness,
        )

    return (axes.major_cm, axes.minor_cm, axes.major_px, axes.minor_px)

def compute_rotated_box(
    contour: np.ndarray,
    px_per_cm: Optional[float] = None,
) -> BoundingBoxResult:
    """
    Calculate the minimum-area rotated bounding box of a contour.

    Returns
    -------
    BoundingBoxResult
        Bounding box dimensions in centimeters and pixels,
        together with the coordinates of its four corners.
    """
    # Compute the smallest rotated rectangle
    rotated_rect = cv2.minAreaRect(contour)

    # Obtain rectangle dimensions in pixels
    _, (width_px, height_px), _ = rotated_rect

    # Obtain the four corner points
    box_points = cv2.boxPoints(rotated_rect)
    box_points = box_points.astype(int)

    # Determine length and width
    box_length_px = max(width_px, height_px)
    box_width_px = min(width_px, height_px)

    # Pixel to centimeter conversion
    if (
        px_per_cm is not None
        and isinstance(px_per_cm, (int, float))
        and px_per_cm > 0
    ):
        inv_px_per_cm = 1.0 / px_per_cm
        box_length_cm = box_length_px * inv_px_per_cm
        box_width_cm = box_width_px * inv_px_per_cm
    else:
        box_length_cm = np.nan
        box_width_cm = np.nan

    return BoundingBoxResult(
        length_cm=box_length_cm,
        width_cm=box_width_cm,
        length_px=box_length_px,
        width_px=box_width_px,
        points=box_points,
    )

def rotate_box(
    contour: np.ndarray,
    px_per_cm: Optional[float] = None,
    img: Optional[np.ndarray] = None,
    draw_box: bool = False,
    box_color: Tuple[int, int, int] = (255, 180, 0),
    box_thickness: int = 3,
) -> Tuple[float, float, float, float]:

    if draw_box and img is None:
        raise ValueError("img must be provided when draw_box=True")

    box = compute_rotated_box(contour, px_per_cm)

    if draw_box:
        from ..visualization.annotations import draw_rotated_box

        draw_rotated_box(
            img=img,
            box=box,
            box_color=box_color,
            box_thickness=box_thickness,
        )

    return (box.length_cm, box.width_cm, box.length_px, box.width_px)


def get_fruit_morphology(
    contour: np.ndarray,
    px_per_cm: Optional[float] = None,
    contour_mode: str = 'raw',
    epsilon: float = 0.002,
    transformed_contour: Optional[np.ndarray] = None,
) -> dict:
    """
    Calculate comprehensive morphological metrics for a fruit contour.

    Applies an optional contour transformation via
    :func:`transform_contour` (modes ``'hull'``, ``'approx'``,
    ``'ellipse'``, ``'circle'``), unless a previously transformed
    contour is provided.

    Area is calculated by counting pixels within the selected contour,
    while perimeter is calculated using ``cv2.arcLength``.
    Circularity is calculated using the polygon area obtained with
    ``cv2.contourArea``.

    Solidity and convexity are always calculated using the original
    contour and its convex hull, independently of contour_mode.

    When ``contour_mode='hull'``, the hull is reused directly to avoid
    redundant computation.

    Parameters
    ----------
    contour : np.ndarray
        Original fruit contour points as returned by
        ``cv2.findContours``. Must contain at least 3 points;
        shorter contours return all ``NaN``.
    px_per_cm : float or None, optional
        Pixel-to-centimeter conversion factor. If ``None`` or invalid,
        all dimensional outputs are in pixels. Default is ``None``.
    contour_mode : str, optional
        Contour transformation applied before metric computation,
        forwarded to :func:`transform_contour`. One of:

        - ``'raw'`` – no transformation (default).
        - ``'hull'`` – convex hull.
        - ``'approx'`` – Douglas-Peucker polygon approximation.
        - ``'ellipse'`` – fitted ellipse.
        - ``'circle'`` – fitted minimum enclosing circle.

    epsilon : float, optional
        Approximation factor forwarded to :func:`transform_contour`
        when ``contour_mode='approx'``. Ignored for other modes.
        Default is 0.002.
    transformed_contour : np.ndarray or None, optional
        Previously transformed contour corresponding to contour_mode.
        If None, the transformation is performed internally when
        required.

    Returns
    -------
    dict of {str : float}
        Dictionary with keys suffixed by the active unit:

        - ``fruit_area_{unit}2`` – contour area in cm² or px².
        - ``fruit_perimeter_{unit}`` – contour perimeter in cm or px.
        - ``'fruit_circularity'`` – ``4π·area / perimeter²``, unitless.
        - ``'fruit_solidity'`` – original contour area divided by
          its convex hull area, unitless.
        - ``'fruit_convexity'`` – convex hull perimeter divided by
          original contour perimeter, unitless.

        All values are ``NaN`` for contours with fewer than 3 points,
        or when the selected contour has zero pixel area or perimeter.
    """
    # Determine unit
    has_calibration = (
        px_per_cm is not None
        and isinstance(px_per_cm, (int, float))
        and px_per_cm > 0
    )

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

    # Reuse a previously transformed contour when available
    if contour_mode == 'raw':
        transformed_contour = contour

    elif transformed_contour is None:
        # Apply contour transformation according to specified mode
        transformed_contour = transform_contour(
            contour=contour,
            contour_mode=contour_mode,
            epsilon=epsilon,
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
    area_px = contour_pixel_area(transformed_contour)  # pixel count
    area_poly = cv2.contourArea(transformed_contour)  # for circularity calculation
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
    circularity = ((4 * np.pi * area_poly) / (perimeter_px ** 2) if perimeter_px > 0 else np.nan)

    # Reuse original contour measurements in raw mode
    if contour_mode == 'raw':
        raw_area_px = area_px
        raw_perimeter_px = perimeter_px
    else:
        raw_area_px = contour_pixel_area(contour)
        raw_perimeter_px = cv2.arcLength(contour, True)

    # Reuse hull if contour_mode is 'hull'
    if contour_mode == 'hull':
        raw_hull = transformed_contour # Already is the convex hull
        raw_hull_area_px = area_px  # Area is already the hull area
        raw_hull_perimeter_px = perimeter_px # Perimeter is already the hull perimeter
    else:
        raw_hull = cv2.convexHull(contour)
        raw_hull_area_px = contour_pixel_area(raw_hull)
        raw_hull_perimeter_px = cv2.arcLength(raw_hull, True)

    # Solidity and convexity are always against the raw contour, independent of contour_mode
    # otherwise, we always have 1 for both (hull vs hull)
    solidity = (raw_area_px / raw_hull_area_px if raw_hull_area_px > 0 else np.nan)
    convexity = (raw_hull_perimeter_px / raw_perimeter_px if raw_perimeter_px > 0 else np.nan)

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
