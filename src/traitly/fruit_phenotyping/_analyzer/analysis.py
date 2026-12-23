# traitly/fruit_phenotyping/_analyzer/analysis

"""Coordinate fruit analysis execution."""

from typing import Optional

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .workspace import AnalysisWorkspace
from ..results_image import ResultsImage
from ..morphology.analysis import analyze_fruits_morphology
from ..color_analysis import analyze_all_fruits_color, get_fruit_color_histograms
from ..visualization.config import VisualizationConfig
from ..visualization.annotations import annotate_all_fruits
from ..color_analysis import get_single_fruit_masks
from ..metadata import ImageMetadata

def validate_analysis_inputs(
    workspace: AnalysisWorkspace) -> None:
    """Validate that the workspace contains detected fruits."""

    if workspace.mask_fruit is None:
        raise ValueError("No mask available. Run generate_fruit_mask() first.")

    if workspace.contours is None:
        raise ValueError("No contours available. Run detect_fruits() first.")

    if workspace.fruit_locule_map is None:
        raise ValueError(
            "No fruit-locule mapping available. "
            "Run detect_fruits() first.")

    if not workspace.fruit_locule_map:
        raise ValueError(
            "No fruits detected. Make sure detect_fruits() "
            "found valid fruit contours before running the analysis.")

def run_morphology_analysis(
    workspace: AnalysisWorkspace,
    *,
    input_path: str,
    px_per_cm: Optional[float],
    label_text: str,
    annotated_img: Optional[np.ndarray],
    previous_results: Optional[ResultsImage],
    annotate: bool,
    **analysis_options) -> ResultsImage:
    """Execute morphology analysis and preserve previous color results."""

    annotation_source = (annotated_img if annotated_img is not None else workspace.img)

    # Preserve previous color results
    saved_color_results = getattr(previous_results, "color_results", None)
    saved_color_image = getattr(previous_results, "color_image", None)

    # Execute morphology analysis
    results = analyze_fruits_morphology(
        img=annotation_source,
        annotate=annotate,
        path=input_path,
        mask=workspace.mask_fruit,
        locule_mask=workspace.active_mask,
        contours=workspace.contours,
        fruit_locule_map=workspace.fruit_locule_map,
        px_per_cm=px_per_cm,
        img_name=workspace.img_name,
        label_text=label_text,
        dilation_factor=workspace.dilation_factor,
        **analysis_options)

    # Restore previous color results
    if saved_color_results is not None:
        results.color_results = saved_color_results

    if saved_color_image is not None:
        results.color_image = saved_color_image

    # Prepare morphology results table
    results.morphology_results = pd.DataFrame(results.morphology_results)

    return results


def run_color_analysis(
    workspace,
    *,
    input_path,
    label_text,
    annotated_img,
    previous_results,
    annotate,
    stat,
    tissue,
    color_space,
    get_color_histogram,
    dark_thresh,
    plot,
    plot_size,
    pericarp_int_color,
    pericarp_int_thickness,
    **annotation_options) -> ResultsImage:
    """Execute color analysis and store the resulting measurements."""
    results = previous_results

    if results is None:
        results = ResultsImage(res_img=None, path=input_path)

    mask = workspace.active_mask
    # Store internal cavity contours for annotation
    inner_contours = {} if annotate else None

    # Prepare image metadata
    img_height, img_width = workspace.img.shape[:2]

    image_record = ImageMetadata(
        image_name=workspace.img_name,
        label=label_text,
        width_px=img_width,
        height_px=img_height).to_dict()

    # Extract color histograms
    if get_color_histogram:
        color_results = get_fruit_color_histograms(
            img=workspace.img,
            hsv_img=workspace.img_hsv,
            label=label_text,
            contours=workspace.contours,
            mask=mask,
            fruit_locule_map=workspace.fruit_locule_map,
            image_name=workspace.img_name,
            color_space=color_space,
            renumber=True,
            normalize=False,
            dark_threshold=dark_thresh,
        )

        records = [{**image_record, **row,} for row in color_results]

    # Extract color statistics
    else:
        color_results = analyze_all_fruits_color(
            img=workspace.img,
            mask=mask,
            contours=workspace.contours,
            fruit_locule_map=workspace.fruit_locule_map,
            stat=stat,
            tissue=tissue,
            renumber=True,
            color_space=color_space,
            dilation_factor=workspace.dilation_factor,
            dark_threshold=dark_thresh,
            inner_contours=inner_contours)

        records = []

        for fruit_id, tissues in color_results.items():
            for tissue_name, features in tissues.items():
                records.append({
                    **image_record,
                    "fruit_id": fruit_id,
                    "tissue": tissue_name,
                    **features})

    # Build color results table
    results.color_results = pd.DataFrame(records)
    results.color_image = None

    if annotate:
        annotation_source = (annotated_img if annotated_img is not None else workspace.img)

        results.color_image = annotation_source.copy()
        config = VisualizationConfig(padding=10, **annotation_options)

        annotate_all_fruits(
            annotated_img=results.color_image,
            contours=workspace.contours,
            fruit_locule_map=workspace.fruit_locule_map,
            config=config,
            pericarp_int_color=pericarp_int_color,
            pericarp_int_thickness=pericarp_int_thickness,
            dilation_factor=workspace.dilation_factor,
            inner_contours=inner_contours)

        if plot:
            plt.figure(figsize=plot_size)
            plt.imshow(cv2.cvtColor(results.color_image, cv2.COLOR_BGR2RGB))
            plt.axis("off")
            plt.show()

    return results

def run_single_fruit_masks(
    workspace,
    *,
    fruit_id=None,
    plot_size=(7, 5),
    overlay=False,
    overlay_legend=False,
    margin=5,
    only_fruit=False,
    dilation_factor=None):
    """Generate and visualize tissue masks for a selected fruit."""

    validate_analysis_inputs(workspace)

    if dilation_factor is not None:
        workspace.dilation_factor = dilation_factor

    return get_single_fruit_masks(
        img=workspace.img,
        mask=workspace.active_mask,
        contours=workspace.contours,
        fruit_locule_map=workspace.fruit_locule_map,
        fruit_id=fruit_id,
        plot_size=plot_size,
        overlay=overlay,
        margin=margin,
        renumber=True,
        overlay_legend=overlay_legend,
        plot=True,
        only_fruit=only_fruit,
        dilation_factor=workspace.dilation_factor)
