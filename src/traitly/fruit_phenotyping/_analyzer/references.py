"""Coordinate reference detection and spatial calibration."""

from typing import List, Optional, Tuple

import numpy as np

from .label import detect_label_info
from .scale import calibrate_scale
from .helpers import plot_reference_rois
from .workspace import AnalysisWorkspace

from traitly.color_correction.color_analysis import _detect_color_checker

def resolve_label(
    workspace: AnalysisWorkspace,
    detect_text: bool,
    languages: List[str],
    gpu: bool,
    skip_qr: bool,
    known_text: Optional[str],
    verbose: bool,
    deprecated: bool = False) -> Optional[str]:
    """Detect the image label and update its reference ROI."""

    label = detect_label_info(
        workspace.img,
        detect_text=detect_text,
        languages=languages,
        gpu=gpu,
        skip_qr=skip_qr,
        known_text=known_text,
        verbose=verbose,
        deprecated=deprecated)

    workspace.label_roi = label.roi

    return label.text


def resolve_scale(
    workspace: AnalysisWorkspace,
    width_cm: Optional[float],
    length_cm: Optional[float],
    diameter_cm: Optional[float],
    fixed_px_per_cm: Optional[float],
    skip_yolo: bool,
    confidence: float,
    font_size: float,
    verbose: bool,
    plot: bool,
    plot_size: Tuple[int, int]) -> Tuple[Optional[float], Optional[np.ndarray]]:
    """Calculate the spatial scale and update the reference ROI."""

    scale = calibrate_scale(
        workspace.img,
        width_cm=width_cm,
        length_cm=length_cm,
        diameter_cm=diameter_cm,
        fixed_px_per_cm=fixed_px_per_cm,
        skip_yolo=skip_yolo,
        confidence=confidence,
        font_size=font_size,
        verbose=verbose)

    workspace.ref_roi = scale.ref_roi

    if plot and workspace.ref_roi:
        plot_reference_rois(
            scale.annotated_img,
            workspace.ref_roi,
            plot_size=plot_size)

    return scale.px_per_cm, scale.annotated_img


def resolve_color_checker(
    workspace: AnalysisWorkspace,
    annotated_img: Optional[np.ndarray],
    plot: bool,
    plot_size: Tuple[int, int],
    verbose: bool):
    """Detect the color checker and update its reference coordinates."""

    source = (
        annotated_img
        if annotated_img is not None
        else workspace.img)

    result = _detect_color_checker(
        source,
        plot=plot,
        plot_size=plot_size,
        verbose=verbose)

    if result is None:
        workspace.checker_coords = None
        return None

    checker_coords, color_charts, _ = result
    workspace.checker_coords = checker_coords

    return color_charts
