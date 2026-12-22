# traitly/fruit_phenotyping/analysis.py

"""
Core morphological analysis functions for fruit phenotyping pipelines.

Provides functions to analyze fruit contours, extract morphological
features, process locules, compute pericarp metrics, and annotate
result images. Designed to be called from higher-level analyzer classes.
"""

# Standard
from typing import List, Dict, Tuple, Optional

# Third party
import cv2
import numpy as np

# Internal
from .config import FruitConfig
from .geometry import calculate_fruit_centroids
from .fruit import prepare_fruit_data, calculate_fruit_metrics
from .structures import FruitMorphologyResult
from .locules import process_locules
from .pericarp import calculate_pericarp_metrics
from .symmetry import calculate_symmetry_metrics, get_unique_locule_counts, precompute_ideal_angles
from .derived import calculate_derived_metrics

from ..results_image import ResultsImage
from ..visualization.annotations import annotate_fruit
from ..metadata import ImageMetadata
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
    analyze_internal: bool = True,
    epsilon: float = 0.002,
    pericarp_int_color: Tuple[int, int, int] = (0, 240, 240),
    pericarp_int_thickness: int = 2,
    dilation_factor: Optional[float] = None,
    mask: Optional[np.ndarray] = None,
    locule_mask: Optional[np.ndarray] = None,
    annotate: bool = True,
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
    analyze_internal : bool, optional
        Whether to analyze internal locule structure. If ``False``,
        only whole-fruit morphological metrics are calculated.
        Default is ``True``.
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

    annotated_img = img.copy() if annotate else None

    # Precalculate angular symmetry data only when required
    precomputed_ideals = None

    if analyze_internal:
        unique_counts = get_unique_locule_counts(fruit_locule_map)
        precomputed_ideals = precompute_ideal_angles(unique_counts)

    # Precalculate fruit centroids data
    fruit_centroids = calculate_fruit_centroids(
        contours,
        mask=mask,
        fruit_ids=list(fruit_locule_map.keys()))

    # If present, filter label contour
    items = fruit_locule_map.items()
    if label_id is not None:
        items = ((fid, locs) for fid, locs in items if fid != label_id)

    img_height, img_width = img.shape[:2]
    image_metadata = ImageMetadata(
        image_name=img_name,
        label=label_text,
        width_px=img_width,
        height_px=img_height)

    image_record = image_metadata.to_dict()

    # Create empty list to save results
    results = []

    # For each fruit and its locules:
    sequential_id = 1

    for fruit_id, locules in items:
        try:
            analysis = analyze_single_fruit_morphology(
                fruit_id=fruit_id,
                locules=locules,
                contours=contours,
                fruit_centroids=fruit_centroids,
                px_per_cm=px_per_cm,
                img_shape=(img_height, img_width),
                config=config,
                precomputed_ideals=precomputed_ideals,
                unit=unit,
                analyze_internal=analyze_internal,
                dilation_factor=dilation_factor,
                locule_mask=locule_mask)

            if analysis is None:
                continue

            # Annotate fruit after completing all measurements
            if annotated_img is not None:
                locule_data = (analysis.locule_metrics.data if analysis.locule_metrics is not None else [])
                inner_contour = (analysis.pericarp_metrics.inner_contour if analysis.pericarp_metrics is not None else None)

                annotate_fruit(
                    img=annotated_img,
                    fruit_contour=analysis.fruit.contour,
                    sequential_id=sequential_id,
                    config=config,
                    fruit_centroid=analysis.fruit.centroid,
                    locule_contours=[locule.contour for locule in locule_data],
                    locule_centroids=[locule.centroid for locule in locule_data],
                    inner_contour=inner_contour,
                    axes=analysis.fruit_metrics.axes,
                    bounding_box=analysis.fruit_metrics.bounding_box,
                    pericarp_int_color=pericarp_int_color,
                    pericarp_int_thickness=pericarp_int_thickness)

            results.append({
                **image_record,
                **analysis.to_record(
                    sequential_id=sequential_id,
                    unit=unit,)
                })

            sequential_id += 1

        except Exception as e:
            print(f"Error processing fruit {fruit_id}: {e}")
            continue

    if config.plot and annotated_img is not None:
        import matplotlib.pyplot as plt
        plt.figure(figsize=config.plot_size)
        plt.imshow(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()

    return ResultsImage(annotated_img, results, path=path)


def analyze_single_fruit_morphology(
    fruit_id: int,
    locules: List[int],
    contours: List[np.ndarray],
    fruit_centroids: List[Optional[Tuple[float, float]]],
    px_per_cm: Optional[float],
    img_shape: Tuple[int, int],
    config: FruitConfig,
    precomputed_ideals: Optional[Dict] = None,
    unit: str = 'px',
    analyze_internal: bool = True,
    dilation_factor: Optional[float] = None,
    locule_mask: Optional[np.ndarray] = None,
) -> Optional[FruitMorphologyResult]:
    """
    Calculate morphological traits and geometry for a single fruit.

    Does not perform annotation, plotting or result formatting.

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
    analyze_internal : bool, optional
        Whether to compute locule, pericarp and symmetry metrics.
        Default is ``True``.
    pericarp_int_color : tuple of int, optional
        BGR color for the internal pericarp contour overlay. Default is
        ``(0, 240, 240)``.
    pericarp_int_thickness : int, optional
        Line thickness for the internal pericarp contour overlay. Default is 2.

    Returns None if a valid fruit centroid cannot be obtained.
    """
    # 1. Prepare fruit data
    fruit_data = prepare_fruit_data(
        fruit_id=fruit_id,
        contours=contours,
        fruit_centroids=fruit_centroids,
        config=config)

    if fruit_data is None:
        return None

    # 2. Calculate fruit metrics
    fruit_result = calculate_fruit_metrics(
        fruit=fruit_data,
        px_per_cm=px_per_cm,
        unit=unit,
        config=config)

    # Return early for external morphology
    if not analyze_internal:
        return FruitMorphologyResult(
            fruit=fruit_data,
            fruit_metrics=fruit_result)

    # 3. Process locules
    locule_result = process_locules(
        locules=locules,
        contours=contours,
        fruit_centroid=fruit_data.centroid,
        px_per_cm=px_per_cm,
        config=config,
        unit=unit,
        locule_mask=locule_mask)

    # 4. Calculate pericarp metrics
    pericarp_result = calculate_pericarp_metrics(
        filtered_locule_ids=locule_result.filtered_ids,
        contours=contours,
        fruit=fruit_data,
        img_shape=img_shape,
        px_per_cm=px_per_cm,
        config=config,
        unit=unit,
        dilation_factor=dilation_factor)

    # 5. Calculate symmetry
    locule_result.symmetry_metrics = calculate_symmetry_metrics(locule_result.data, precomputed_ideals)

    # 6. Calculate derived metrics
    derived_metrics = calculate_derived_metrics(fruit_result.metrics, pericarp_result.metrics, locule_result.metrics, unit)

    return FruitMorphologyResult(
        fruit=fruit_data,
        fruit_metrics=fruit_result,
        locule_metrics=locule_result,
        pericarp_metrics=pericarp_result,
        derived_metrics=derived_metrics)
