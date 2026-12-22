"""Coordinate fruit analysis execution."""

from typing import Optional

import numpy as np
import pandas as pd

from .workspace import AnalysisWorkspace

from ..results_image import ResultsImage
from ..morphology.analysis import analyze_fruits_morphology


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
