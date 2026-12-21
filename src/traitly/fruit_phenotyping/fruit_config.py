# traitly/fruit_phenotyping/analysis.py

"""
Core morphological analysis functions for fruit phenotyping pipelines.

Provides functions to analyze fruit contours, extract morphological
features, process locules, compute pericarp metrics, and annotate
result images. Designed to be called from higher-level analyzer classes.
"""

# Standard
from typing import List, Dict, Tuple, Optional, Any

# Third party
import cv2
import numpy as np

# Internal
from .segmentation.contours import get_internal_pericarp_contour
from .morphology.config import FruitConfig
from .morphology.geometry import calculate_fruit_centroids
from .morphology.fruit import prepare_fruit_data, calculate_fruit_metrics
from .morphology.structures import LoculeData, LoculeMetricsResult
from .morphology.locules import (
    precalculate_locules_data, calculate_locule_statistics, process_locules)
from .morphology.pericarp import calculate_pericarp_thickness_radial, calculate_internal_cavity_area
from .results_image import ResultsImage
from .visualization.annotations import (
    draw_fruit, draw_axes, draw_rotated_box, draw_locules, draw_internal_pericarp)


from .morphology.symmetry import (
    angular_symmetry,
    radial_symmetry,
    get_unique_locule_counts,
    precompute_ideal_angles
    )


##########################
# Morphological analysis #
##########################

def analyze_fruits_morphology(
    img: np.ndarray,
    contours: List[np.ndarray],
    fruit_locule_map: Dict[int, List[int]],
    px_per_cm: Optional[float],
    img_name: str,
    label_text: str,
    label_id: Optional[int] = None,
    path: Optional[str] = None,
    is_locule: bool = True,
    epsilon: float = 0.002,
    pericarp_int_color: Tuple[int, int, int] = (0, 240, 240),
    pericarp_int_thickness: int = 2,
    dilation_factor: Optional[float] = None,
    mask: Optional[np.ndarray] = None,
    locule_mask: Optional[np.ndarray] = None,
    **kwargs
) -> ResultsImage:
    """
    Analyze fruit contours and extract morphological features.

    Iterates over every fruit in ``fruit_locule_map``, delegates per-fruit
    analysis to :func:`_analyze_single_fruit_morphology`, and accumulates
    results into a :class:`ResultsImage`. Symmetry precomputation via
    :func:`precompute_ideal_angles` and centroid precomputation via
    :func:`calculate_fruit_centroids` are performed once before the loop
    to avoid redundant work.

    Parameters
    ----------
    img : np.ndarray
        Input image in BGR format.
    contours : list of np.ndarray
        All detected contours from the segmentation step.
    fruit_locule_map : dict of {int : list of int}
        Mapping from fruit contour index to list of locule contour indices.
    px_per_cm : float or None
        Pixel-to-centimeter conversion factor. Pass ``None`` to work in pixel units.
    img_name : str
        Filename or identifier of the source image, stored in results.
    label_text : str
        Treatment or label identifier stored in results.
    label_id : int or None, optional
        Contour index of the calibration/label region to exclude from analysis.
        Default is ``None``.
    path : str or None, optional
        Filesystem path to the original image, stored in the returned
        :class:`ResultsImage`. Default is ``None``.
    is_locule : bool, optional
        Whether to analyze internal locule structure. If ``False``, locule,
        pericarp, and symmetry metrics are set to ``NaN``. Default is ``True``.
    epsilon : float, optional
        Approximation factor for contour simplification when
        ``contour_mode='approx'``. Default is 0.002.
    pericarp_int_color : tuple of int, optional
        BGR color for the internal pericarp contour overlay. Default is
        ``(0, 240, 240)``.
    pericarp_int_thickness : int, optional
        Line thickness for the internal pericarp contour overlay. Default is 2.
    **kwargs
        Additional keyword arguments forwarded to :class:`FruitConfig`.

    Returns
    -------
    ResultsImage
        Object containing the annotated image and a list of per-fruit
        morphological result dictionaries.
    """
    if dilation_factor is not None and dilation_factor <= 0:
        raise ValueError(f"dilation_factor must be positive, got {dilation_factor}")

    config_dict = {k: v for k, v in kwargs.items()
                   if k in FruitConfig.__dataclass_fields__}
    config_dict['epsilon'] = epsilon


    config = FruitConfig(**config_dict)

    has_calibration = px_per_cm is not None and px_per_cm > 0
    unit = 'cm' if has_calibration else 'px'

    original_img = img.copy()

    # Precalculate angular symmetry data
    unique_counts = get_unique_locule_counts(fruit_locule_map)
    precomputed_ideals = precompute_ideal_angles(unique_counts)

    # Precalculate fruit centroids data
    fruit_centroids = calculate_fruit_centroids(
        contours,
        mask=mask,
        fruit_ids=list(fruit_locule_map.keys()),
    )

    # If present, filter label contour
    items = fruit_locule_map.items()
    if label_id is not None:
        items = ((fid, locs) for fid, locs in items if fid != label_id)

    # Create empty list to save results
    results = []

    # For each fruit and its locules:
    sequential_id = 1

    for fruit_id, locules in items:
        try:

            result = _analyze_single_fruit_morphology(
                fruit_id=fruit_id,
                locules=locules,
                contours=contours,
                fruit_centroids=fruit_centroids,
                annotated_img=original_img,
                px_per_cm=px_per_cm,
                img_name=img_name,
                label_text=label_text,
                sequential_id=sequential_id,
                img_shape=img.shape[:2],
                config=config,
                precomputed_ideals=precomputed_ideals,
                unit = unit,
                pericarp_int_color = pericarp_int_color,
                pericarp_int_thickness = pericarp_int_thickness,
                is_locule = is_locule,
                dilation_factor = dilation_factor,
                locule_mask = locule_mask,
            )

            if result is not None:
                results.append(result)
                sequential_id += 1

        except Exception as e:
            print(f"Error processing fruit {fruit_id}: {e}")
            continue

    if config.plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=config.plot_size)
        plt.imshow(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

    return ResultsImage(
        original_img,
        results,
        path=path
    )
#######################################
# Single fruit morphological analysis #
#######################################

def _analyze_single_fruit_morphology(
    fruit_id: int,
    locules: List[int],
    contours: List[np.ndarray],
    fruit_centroids: List[Optional[Tuple[float, float]]],
    annotated_img: np.ndarray,
    px_per_cm: Optional[float],
    img_name: str,
    label_text: str,
    sequential_id: int,
    img_shape: Tuple[int, int],
    config: FruitConfig,
    precomputed_ideals: Optional[Dict] = None,
    unit: str = 'px',
    is_locule: bool = True,
    pericarp_int_color: Tuple[int, int, int] = (0, 240, 240),
    pericarp_int_thickness: int = 2,
    dilation_factor: Optional[float] = None,
    locule_mask: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Analyze a single fruit and return its morphological metrics.

    Orchestrates the full per-fruit pipeline by calling, in order:
    :func:`prepare_fruit_data`, :func:`_calculate_fruit_metrics`,
    :func:`_process_locules`, :func:`_calculate_pericarp_metrics`,
    :func:`_calculate_symmetry_metrics`, :func:`_calculate_derived_metrics`,
    :func:`_annotate_fruit`, and :func:`_format_results`.

    Parameters
    ----------
    fruit_id : int
        Index into ``contours`` identifying the fruit contour.
    locules : list of int
        Indices into ``contours`` for locules belonging to this fruit.
    contours : list of np.ndarray
        Full list of all detected contours.
    fruit_centroids : list of tuple of float or None
        Precomputed ``(cx, cy)`` centroids for every contour. Entry is
        ``None`` if the centroid could not be computed.
    annotated_img : np.ndarray
        BGR image that is modified in-place with overlays and annotations.
    px_per_cm : float or None
        Pixel-to-centimeter conversion factor. ``None`` means pixel units.
    img_name : str
        Image filename stored in the result dictionary.
    label_text : str
        Treatment or label identifier stored in the result dictionary.
    sequential_id : int
        One-based display ID assigned to this fruit in annotation order.
    img_shape : tuple of int
        ``(height, width)`` of the image, used for boundary checks.
    config : FruitConfig
        Configuration dataclass with all tunable analysis parameters.
    precomputed_ideals : dict or None, optional
        Precomputed ideal angle arrays keyed by locule count, used to
        accelerate angular symmetry calculation. Default is ``None``.
    unit : str, optional
        Active measurement unit, either ``'cm'`` or ``'px'``.
        Default is ``'px'``.
    is_locule : bool, optional
        Whether to compute locule, pericarp and symmetry metrics.
        Default is ``True``.
    pericarp_int_color : tuple of int, optional
        BGR color for the internal pericarp contour overlay. Default is
        ``(0, 240, 240)``.
    pericarp_int_thickness : int, optional
        Line thickness for the internal pericarp contour overlay. Default is 2.

    Returns
    -------
    dict of {str : Any} or None
        Flat dictionary of all morphological metrics for the fruit as
        returned by :func:`_format_results`, or ``None`` if the fruit
        centroid could not be determined in :func:`prepaare_fruit_data`.
    """
    # 1. Prepare fruit data

    fruit_data = prepare_fruit_data(fruit_id=fruit_id, contours=contours,
        fruit_centroids=fruit_centroids, config=config)

    if fruit_data is None:
        return None

    draw_fruit(img=annotated_img, fruit=fruit_data, config=config)

    # 2. Calculate fruit metrics
    fruit_result = calculate_fruit_metrics(fruit=fruit_data, px_per_cm=px_per_cm, unit=unit, config=config)

    fruit_metrics = fruit_result.metrics

    # Draw axes and bounding box
    draw_axes(img=annotated_img, axes=fruit_result.axes)
    draw_rotated_box(img=annotated_img, box=fruit_result.bounding_box)

    unit_suffix = 'cm2' if unit == 'cm' else 'px2'

    if is_locule:
        # 3. Process locules
        locule_result = process_locules(
            locules=locules,
            contours=contours,
            fruit_centroid=fruit_data.centroid,
            px_per_cm=px_per_cm,
            config=config,
            unit=unit,
            locule_mask=locule_mask)

        draw_locules(
            img=annotated_img,
            locules=locule_result.data,
            config=config)

        # 4. Calculate pericarp metrics
        pericarp_metrics = _calculate_pericarp_metrics(
            locule_result.filtered_ids,
            contours,
            fruit_data.contour,
            fruit_data.centroid,
            annotated_img,
            img_shape,
            px_per_cm,
            config,
            unit,
            pericarp_int_color,
            pericarp_int_thickness,
            dilation_factor=dilation_factor,
            fruit_id=fruit_id)

        # 5. Calculate symmetry
        symmetry_metrics = _calculate_symmetry_metrics(locule_result.data,
            config, precomputed_ideals)

    else:
        # When no locules, assign NaN defaults
        locule_result = LoculeMetricsResult(
            data=[],
            metrics=calculate_locule_statistics(locules_data=[], px_per_cm=px_per_cm,unit=unit)
        )

        pericarp_metrics = {
            f'internal_cavity_area_{unit_suffix}': np.nan,
        }

        symmetry_metrics = {
            'locules_angular_symmetry': np.nan,
            'locules_radial_symmetry': np.nan,
        }

    # 6. Calculate derived metrics (always runs)
    derived_metrics = _calculate_derived_metrics(fruit_metrics, pericarp_metrics,
        locule_result.metrics, unit)

    # 7. Annotate image
    _annotate_fruit(fruit_data.contour, sequential_id, locule_result.count,
        annotated_img, img_shape, config)

    return _format_results(
        img_name=img_name,
        label_text=label_text,
        sequential_id=sequential_id,
        fruit_metrics=fruit_metrics,
        locule_result=locule_result,
        pericarp_metrics=pericarp_metrics,
        symmetry_metrics=symmetry_metrics,
        derived_metrics=derived_metrics,
        unit=unit)


def _calculate_pericarp_metrics(
    filtered_locule_ids: List[int],
    contours: List[np.ndarray],
    fruit_contour: np.ndarray,
    fruit_centroid: Tuple[float, float],
    annotated_img: np.ndarray,
    img_shape: Tuple[int, int],
    px_per_cm: Optional[float],
    config: FruitConfig,
    unit: str,
    pericarp_int_color: Tuple[int, int, int] = (0, 240, 240),
    pericarp_int_thickness: int = 2,
    dilation_factor: Optional[float] = None,
    fruit_id: Optional[int] = None
) -> Dict[str, float]:
    """
    Calculate internal cavity area and pericarp thickness metrics for a single fruit.

    Obtains the internal contour using :func:`get_internal_pericarp_contour` and reuses it for area
    calculation, radial thickness estimation, and visualization.

    Parameters
    ----------
    filtered_locule_ids : list of int
        Contour indices of locules that passed area filtering, forwarded
        to :func:`calculate_internal_cavity_area` and
        :func:`get_internal_pericarp_contour`.
    contours : list of np.ndarray
        Full list of all detected contours, forwarded to
        :func:`calculate_internal_cavity_area` and
        :func:`get_internal_pericarp_contour`.
    fruit_contour : np.ndarray
        Processed outer fruit contour forwarded to
        :func:`morphology.locules.calculate_pericarp_thickness_radial` as the outer boundary.
    fruit_centroid : tuple of float
        ``(cx, cy)`` centroid of the fruit used as the ray origin by
        :func:`morphology.locules.calculate_pericarp_thickness_radial`.
    annotated_img : np.ndarray
        BGR image modified in-place by :func:`draw_internal_pericarp()`
        with the internal pericarp contour overlay.
    img_shape : tuple of int
        ``(height, width)`` of the image, forwarded to
        :func:`morphology.locules.calculate_pericarp_thickness_radial`.
    px_per_cm : float or None
        Pixel-to-centimeter conversion factor forwarded to
        :func:`calculate_internal_cavity_area` and
        :func:`morphology.locules.calculate_pericarp_thickness_radial`. ``None`` means pixel
        units.
    config : FruitConfig
        Configuration forwarded to :func:`morphology.locules.calculate_pericarp_thickness_radial`
        for :attr:`~FruitConfig.num_rays`.
    unit : str
        Active measurement unit, either ``'cm'`` or ``'px'``. Controls
        which area value is selected and which thickness keys are retained.
    pericarp_int_color : tuple of int, optional
        BGR color for the internal pericarp contour overlay, forwarded to
        :func:`draw_internal_pericarp()`. Default is ``(0, 240, 240)``.
    pericarp_int_thickness : int, optional
        Line thickness for the internal pericarp contour overlay, forwarded
        to :func:`draw_internal_pericarp()`. Default is 2.

    Returns
    -------
    dict of {str : float}
        Dictionary with ``internal_cavity_area_{unit_suffix}`` and
        radial thickness statistics from
        :func:`morphology.locules.calculate_pericarp_thickness_radial`, all keyed by the
        active unit suffix.
    """

    # Validate dilation factor
    if dilation_factor is not None and dilation_factor <= 0:
        raise ValueError(
            f"dilation_factor must be positive, got {dilation_factor}"
        )

    # Get internal pericarp contour
    if not filtered_locule_ids:
        inner_contour = np.array([])
    else:
        inner_contour = get_internal_pericarp_contour(
            locules=filtered_locule_ids,
            contours=contours,
            dilation_factor=dilation_factor,
            img_shape=img_shape,
            fruit_id=fruit_id)

    # Draw internal pericarp contour
    draw_internal_pericarp(img=annotated_img, inner_contour=inner_contour,
        contour_color=pericarp_int_color, contour_thickness=pericarp_int_thickness)

    # Internal cavity area (returns both cm2 and px2)
    inner_area_cm2, inner_area_px2 = calculate_internal_cavity_area(inner_contour=inner_contour,
        px_per_cm=px_per_cm)

    # Calculate thickness (returns dict with _cm or _px keys)
    thickness_stats = calculate_pericarp_thickness_radial(outer_contour=fruit_contour,
        inner_contour=inner_contour, fruit_centroid=fruit_centroid, img_shape=img_shape,
        num_rays=config.num_rays, px_per_cm=px_per_cm)

    # Select correct area values based on unit
    # For internal (inner) area
    inner_area = inner_area_cm2 if unit == 'cm' else inner_area_px2

    # Filter thickness stats to only include the active unit
    thickness_filtered = {
        k: v for k, v in thickness_stats.items()
        if unit in k or 'cv_' in k or 'relative' in k
    }

    # Use cm2 for area when unit is cm, px when unit is px
    unit_suffix = 'cm2' if unit == 'cm' else 'px2'

    return {
       f'internal_cavity_area_{unit_suffix}': inner_area,
        **thickness_filtered
    }

def _calculate_symmetry_metrics(
    locules_data: List[LoculeData],
    config: FruitConfig,
    precomputed_ideals: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Calculate angular and radial symmetry scores for a fruit's locules.

    Delegates angular symmetry to :func:`angular_symmetry` and radial
    symmetry to :func:`radial_symmetry`. Returns ``NaN`` for both scores
    if fewer than two locules are present.

    Parameters
    ----------
    locules_data : list of dict
        Per-locule data dicts as returned by :func:`precalculate_locules_data`.
        Must contain at minimum the angle and distance information consumed
        by :func:`angular_symmetry` and :func:`radial_symmetry`.
    precomputed_ideals : dict of {int : np.ndarray} or None, optional
        Precomputed ideal angle arrays keyed by locule count, forwarded to
        :func:`angular_symmetry` to avoid redundant computation across
        fruits. Default is ``None``.

    Returns
    -------
    dict of {str : float}
        Dictionary with keys:

        - ``'locules_angular_symmetry'`` – mean angular error in radians from
          :func:`angular_symmetry`, or ``NaN`` if fewer than 2 locules.
        - ``'locules_radial_symmetry'`` – score in [0, 1] from
          :func:`radial_symmetry`, or ``NaN`` if fewer than 2 locules.
    """

    if len(locules_data) < 2:
        return {
            'locules_angular_symmetry': np.nan,
            'locules_radial_symmetry': np.nan
        }

    angular_sym = angular_symmetry(
        locules_data,
        precomputed_ideals=precomputed_ideals
    )

    radial_sym = radial_symmetry(locules_data)

    return {
        'locules_angular_symmetry': angular_sym,
        'locules_radial_symmetry': radial_sym

    }


def _calculate_derived_metrics(
    fruit_metrics: Dict[str, float],
    pericarp_metrics: Dict[str, float],
    locule_metrics: Dict[str, float],
    unit: str,
) -> Dict[str, float]:
    """
    Calculate derived area ratios and compactness from primary metrics.

    All inputs are expected to share the same unit system (``'cm'`` or
    ``'px'``), controlled by ``unit``. Values are retrieved directly from
    the dictionaries returned by :func:`_calculate_fruit_metrics`,
    :func:`_calculate_pericarp_metrics`.

    Parameters
    ----------
    fruit_metrics : dict of {str : float}
        Morphological metrics as returned by :func:`_calculate_fruit_metrics`.
    pericarp_metrics : dict of {str : float}
        Pericarp metrics as returned by :func:`_calculate_pericarp_metrics`.
    locule_metrics : dict of {str : float}
        Locule statistics as returned by :func:`calculate_locule_statistics`.
    unit : str
        Active measurement unit, either ``'cm'`` or ``'px'``. Controls
        which keys are retrieved from input dicts and which suffixes appear
        in output keys.

    Returns
    -------
    dict of {str : float}
        Derived metrics including:

        - ``'fruit_compactness'`` – fruit area divided by bounding box area.
        - ``outer_pericarp_area_{unit_suffix}``
        - ``internal_flesh_area_{unit_suffix}``
        - ``locules_total_area_{unit_suffix}``
        - ``'outer_pericarp_to_fruit_ratio'``
        - ``'internal_flesh_to_fruit_ratio'``
        - ``'locules_to_fruit_ratio'``
        - ``'locules_to_cavity_ratio'``

    Warnings
    --------
    Key lookup for ``box_length`` and ``box_width`` currently uses
    ``f'box_length_{unit}'`` instead of ``f'fruit_box_length_{unit}'``,
    which will always return 0 and cause ``fruit_compactness`` to be
    ``NaN``.
    """

    unit_suffix = 'cm2' if unit == 'cm' else 'px2'

    # Reuse fruit, pericarp and locule metrics
    fruit_area = fruit_metrics.get(f'fruit_area_{unit_suffix}', 0)
    inner_area = pericarp_metrics.get(f'internal_cavity_area_{unit_suffix}', 0)
    box_len = fruit_metrics.get(f'fruit_box_length_{unit}', 0)
    box_wid = fruit_metrics.get(f'fruit_box_width_{unit}', 0)
    locules_total_area = locule_metrics.get(f'locules_total_area_{unit_suffix}', np.nan)

    # Calculate derived metrics
    compactness = fruit_area / (box_len * box_wid) if (box_len > 0 and box_wid > 0) else np.nan

    outer_pericarp_area = fruit_area - inner_area
    internal_pericarp_area = inner_area - locules_total_area
    result = {
    'fruit_compactness': compactness,


    # Absolute metrics
    f'outer_pericarp_area_{unit_suffix}': outer_pericarp_area,
    f'internal_flesh_area_{unit_suffix}': internal_pericarp_area,

    # Ratios y percentages
    'outer_pericarp_to_fruit_ratio': outer_pericarp_area / fruit_area if fruit_area > 0 else np.nan,
    'internal_flesh_to_fruit_ratio': internal_pericarp_area / fruit_area if fruit_area > 0 else np.nan,
    'locules_to_fruit_ratio': locules_total_area / fruit_area if fruit_area > 0 else np.nan,
    'locules_to_cavity_ratio': locules_total_area / inner_area if inner_area > 0 else np.nan,
    }

    return result


def _annotate_fruit(
    fruit_contour: np.ndarray,
    sequential_id: int,
    n_locules: int,
    annotated_img: np.ndarray,
    img_shape: Tuple[int, int],
    config: FruitConfig,
) -> None:
    """
    Draw a text label annotation onto the fruit in the annotated image.

    Computes label placement from ``cv2.boundingRect`` applied to
    ``fruit_contour``, then draws a semi-transparent background rectangle
    and multi-line text using ``cv2.putText``. Position is controlled by
    :attr:`~FruitConfig.label_position` and clamped to stay within image
    boundaries.

    Parameters
    ----------
    fruit_contour : np.ndarray
        Processed fruit contour used by ``cv2.boundingRect`` to derive
        the anchor point for label placement.
    sequential_id : int
        One-based display ID shown in the annotation label.
    n_locules : int
        Number of locules shown in the label. If 0, only the fruit ID
        is shown.
    annotated_img : np.ndarray
        BGR image modified in-place with the background rectangle
        (:attr:`~FruitConfig.label_background_color`) and text
        (:attr:`~FruitConfig.text_color`, :attr:`~FruitConfig.font_scale`,
        :attr:`~FruitConfig.font_thickness`).
    img_shape : tuple of int
        ``(height, width)`` of the image, used to clamp the label
        position within bounds.
    config : FruitConfig
        Configuration with :attr:`~FruitConfig.label_position`,
        :attr:`~FruitConfig.padding`, :attr:`~FruitConfig.line_spacing`,
        and all font and color settings.

    Returns
    -------
    None
    """

    x, y, w, h = cv2.boundingRect(fruit_contour) # Not rotated

    if n_locules == 0:
            text = f"id {sequential_id}"
    else:
            text = f"id {sequential_id}: \n{n_locules} loc"

    # Calculate text dimensions
    font = cv2.FONT_HERSHEY_SIMPLEX
    (size_w, size_h), _ = cv2.getTextSize("Test", font, config.font_scale, config.font_thickness)

    single_line_height = size_h
    num_lines = text.count('\n') + 1
    total_height = (single_line_height * num_lines) + (15 * (num_lines - 1))


    # Calculate max text width
    text_width = max([
        cv2.getTextSize(line, font, config.font_scale, config.font_thickness)[0][0]
        for line in text.split('\n')
    ])

    # Calculate position based on label_position
    img_height, img_width = img_shape

    if config.label_position == 'none':
        return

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
        roi = annotated_img[y1:y2, x1:x2]
        bg = np.full_like(roi, config.label_background_color)
        cv2.addWeighted(bg, 0.5, roi, 0.5, 0, dst=roi)

    # Draw text
    for i, line in enumerate(text.split('\n')):
        y_offset = text_y - (total_height - single_line_height) + \
                   (i * (single_line_height + config.line_spacing))
        cv2.putText(
            annotated_img, line, (text_x, y_offset),
            font, config.font_scale, config.text_color,
            config.font_thickness, cv2.LINE_AA
        )

    return None


def _format_results(
    img_name: str,
    label_text: str,
    sequential_id: int,
    fruit_metrics: Dict[str, float],
    locule_result: LoculeMetricsResult,
    pericarp_metrics: Dict[str, float],
    symmetry_metrics: Dict[str, float],
    derived_metrics: Dict[str, float],
    unit: str,
) -> Dict[str, Any]:
    """
    Assemble all per-fruit metrics into a flat result dictionary.

    Merges outputs from :func:`calculate_fruit_metrics`,
    :func:`process_locules`, :func:`_calculate_pericarp_metrics`,
    :func:`_calculate_symmetry_metrics`, and
    :func:`_calculate_derived_metrics` into a single flat dictionary
    suitable for appending to a results list or converting to a
    ``pd.DataFrame`` row. Individual locule geometric data are not
    included in the output.

    Parameters
    ----------
    img_name : str
        Image filename stored under the ``'image_name'`` key.
    label_text : str
        Treatment or label identifier stored under the ``'label'`` key.
    sequential_id : int
        One-based display ID stored under the ``'fruit_id'`` key.
    fruit_metrics : dict of {str : float}
        Morphological metrics as returned in
        :attr:`FruitMetricsResult.metrics`.
    locule_result : LoculeMetricsResult
        Filtered locule data and morphological statistics as returned
        by :func:`process_locules`. Only the locule count and
        numerical metrics are included in the output.
    pericarp_metrics : dict of {str : float}
        Pericarp metrics as returned by :func:`_calculate_pericarp_metrics`.
    symmetry_metrics : dict of {str : float}
        Symmetry scores as returned by :func:`_calculate_symmetry_metrics`.
    derived_metrics : dict of {str : float}
        Derived ratios and areas as returned by
        :func:`_calculate_derived_metrics`.
    unit : str
        Active measurement unit (``'cm'`` or ``'px'``), stored under the
        ``'unit'`` key.

    Returns
    -------
    dict of {str : Any}
        Flat dictionary combining identification fields and all metric
        groups, ready for downstream aggregation.
    """

    # Morphology results
    morphology_results = {
        # Identification
        'image_name': img_name,
        'label': label_text,
        'fruit_id': sequential_id,
        'n_locules': locule_result.count,
        'unit': unit,

        # Metrics filtered to single unit (cm or px)
        **fruit_metrics,
        **locule_result.metrics,
        **pericarp_metrics,
        **symmetry_metrics,
        **derived_metrics
    }

    return morphology_results
