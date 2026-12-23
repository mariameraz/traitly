# traitly/fruit_phenotyping/segmentation/contours.py

"""
Contour processing utilities for fruit segmentation.

Provides functions to extract and transform fruit contours,
delimit internal pericarp regions, and calculate pixel-based
areas from contours and binary masks.
"""

from typing import List, Tuple, Optional

import cv2
import numpy as np

def transform_contour(
    contour: np.ndarray,
    contour_mode: str = 'raw',
    epsilon: float = 0.002,
) -> np.ndarray:
    """
    Optionally transform a contour.

    Applies the transformation specified by ``contour_mode``:

    - ``'raw'`` – returns the original contour unchanged.
    - ``'hull'`` – replaces with the convex hull via ``cv2.convexHull``.
    - ``'approx'`` – simplifies with Douglas-Peucker via
      ``cv2.approxPolyDP``, using ``epsilon * perimeter`` as the
      tolerance.
    - ``'ellipse'`` – fits an ellipse via ``cv2.fitEllipse`` and
      converts to a polygon via ``cv2.ellipse2Poly``. Requires at least
      5 contour points.
    - ``'circle'`` – fits the minimum enclosing circle via
      ``cv2.minEnclosingCircle`` and samples 36 equally spaced points.

    Parameters
    ----------
    contour : np.ndarray
        Contour in OpenCV format.
    contour_mode : str, optional
        Transformation to apply. One of ``'raw'``, ``'hull'``,
        ``'approx'``, ``'ellipse'``, ``'circle'``. Default is ``'raw'``.
    epsilon : float, optional
        Approximation factor for ``'approx'`` mode. Multiplied by the
        contour perimeter to obtain the absolute tolerance. Default is
        0.002.

    Returns
    -------
    np.ndarray
        Transformed contour in OpenCV format ``(N, 1, 2)``.

    Raises
    ------
    ValueError
        If ``contour_mode`` is not one of the supported modes, or if
        ``'ellipse'`` mode is requested on a contour with fewer than 5
        points.
    """
    valid_modes = ['raw', 'hull', 'approx', 'ellipse', 'circle']

    if contour_mode not in valid_modes:
        raise ValueError(
            f"contour_mode must be one of {valid_modes}, "
            f"got '{contour_mode}'")

    if contour_mode == 'hull':
        contour = cv2.convexHull(contour)

    elif contour_mode == 'approx':
        peri = cv2.arcLength(contour, True)
        epsilon = epsilon * peri
        contour = cv2.approxPolyDP(contour, epsilon, True)

    elif contour_mode == 'ellipse':
        if len(contour) < 5:
            raise ValueError(
                "Ellipse fitting requires at least 5 contour points")

        ellipse = cv2.fitEllipse(contour)
        center = (int(ellipse[0][0]), int(ellipse[0][1]))
        axes = (int(ellipse[1][0] / 2), int(ellipse[1][1] / 2))
        angle = int(ellipse[2])

        contour = cv2.ellipse2Poly(
            center, axes, angle, 0, 360, 2
        ).reshape(-1, 1, 2)

    elif contour_mode == 'circle':
        (x, y), radius = cv2.minEnclosingCircle(contour)
        center = (int(x), int(y))
        radius = int(radius)

        angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)

        circle_points = np.column_stack([
            center[0] + radius * np.cos(angles),
            center[1] + radius * np.sin(angles)
        ]).astype(np.int32)

        contour = circle_points.reshape(-1, 1, 2)

    return contour


def get_internal_pericarp_contour(
    locules: List[int],
    contours: List[np.ndarray],
    dilation_factor: Optional[float] = None,
    img_shape: Optional[Tuple] = None,
    fruit_id: Optional[int] = None,
) -> np.ndarray:
    # Validate dilation factor
    if dilation_factor is not None and dilation_factor <= 0:
        raise ValueError(f"dilation_factor must be positive, got {dilation_factor}")

    if not locules:
        return np.array([]) # avoid analysing fruits with no locules (impossible to get the internal pericarp contour)

    all_points = np.vstack([contours[i] for i in locules]) # take all the points from all the locule contours

    # OPTION 1, dilated mask
    if dilation_factor:
        if img_shape is None:
            raise ValueError("img_shape is required when dilation_factor is provided")

        # For each fruit, crop the binary mask around its bounding box to optimize the process
        ref = contours[fruit_id] if fruit_id is not None else all_points
        x, y, w, h = cv2.boundingRect(ref)
        pad = 5 # add extra space between the box and the contour boundary
        x1, y1 = max(x - pad, 0), max(y - pad, 0)
        x2, y2 = min(x + w + pad, img_shape[1]), min(y + h + pad, img_shape[0])

        # Generarate a new mask of the locules using the previous info
        roi_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        shifted = [contours[i] - np.array([[[x1, y1]]]) for i in locules]

        for c in shifted:
            cv2.drawContours(roi_mask, [c], -1, 255, -1)

        areas = [cv2.contourArea(contours[i]) for i in locules]

        radius_float = np.sqrt(np.mean(areas) / np.pi) * dilation_factor

        mean_radius = int(radius_float)
        mean_radius = max(mean_radius, 3)

        print(f"Debbuging: {fruit_id}")
        print(f"Locule areas: {areas}")
        print(f"Radius before int: {radius_float:.17g}")
        print(f"Mean radius: {mean_radius}")
        print(f"ROI pixels: {np.count_nonzero(roi_mask)}")

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mean_radius * 2 + 1,) * 2)

        print(f"Kernel shape: {kernel.shape}")
        print(f"Kernel sum: {kernel.sum()}")

        dilated = cv2.dilate(roi_mask, kernel, iterations=2)

        print(f"Dilated pixels: {np.count_nonzero(dilated)}")

        print("OpenCV version:", cv2.__version__)
        print("IPP enabled:", cv2.ipp.useIPP())
        print("Optimizations enabled:", cv2.useOptimized())

        dist = cv2.distanceTransform(dilated, cv2.DIST_L2, 5)
        thresh = dist[roi_mask > 0].min()

        near = np.abs(dist - thresh) <= 1e-3
        values, counts = np.unique(dist[near], return_counts=True)
        print("Distances near threshold:")

        for value, count in zip(values, counts):
            print(f"{value:.17g}: {count} pixels")

        print(f"Distance dtype: {dist.dtype}")
        print(f"Distance threshold: {thresh:.17g}")

        snapped = (dist >= thresh).astype(np.uint8) * 255

        print(f"Snapped pixels: {np.count_nonzero(snapped)}")

        k_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        snapped = cv2.morphologyEx(snapped, cv2.MORPH_CLOSE, k_smooth)

        print(f"Smoothed pixels: {np.count_nonzero(snapped)}")

        cnts, _ = cv2.findContours(snapped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not cnts:
            return cv2.convexHull(all_points)

        best = max(cnts, key=cv2.contourArea)

        print(f"Final contour area: {cv2.contourArea(best)}")
        return (best + np.array([[[x1, y1]]], dtype=np.int32)).astype(np.int32)
    else: # option 2, convex hull
        return cv2.convexHull(all_points)


def contour_pixel_area(contour: np.ndarray) -> int:
    """Pixels inside the filled contour (boundary included)."""
    x, y, w, h = cv2.boundingRect(contour)
    roi = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(roi, [contour - [x, y]], -1, 255, cv2.FILLED)
    return int(cv2.countNonZero(roi))


def locule_pixel_area(contour: np.ndarray, mask: np.ndarray) -> int:
    """Exact hole pixels: filled locule contour AND mask == 0."""
    x, y, w, h = cv2.boundingRect(contour)
    roi = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(roi, [contour - [x, y]], -1, 255, cv2.FILLED)
    m = mask[y:y + h, x:x + w]
    roi = roi[:m.shape[0], :m.shape[1]] # safe if contour touches the border
    return int(np.count_nonzero((roi > 0) & (m == 0)))
