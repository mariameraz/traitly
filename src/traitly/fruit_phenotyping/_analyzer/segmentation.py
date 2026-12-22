"""Coordinate fruit segmentation operations."""

import cv2
import numpy as np

from traitly.fruit_phenotyping.segmentation.mask import create_mask, create_mask_locules

from .helpers import _fill_box
from .workspace import AnalysisWorkspace


def remove_reference_regions(
    mask: np.ndarray,
    workspace: AnalysisWorkspace,
    roi_expansion: int = 0,) -> np.ndarray:
    """Remove label, size reference and color checker regions."""

    mask_rois = np.zeros_like(mask)

    # Remove label regions
    for box in workspace.label_roi or []:
        _fill_box(mask_rois, box["x"], box["y"], box["width"], box["height"])

    # Remove size reference regions
    for contour in workspace.ref_roi or []:
        x, y, w, h = cv2.boundingRect(contour)
        _fill_box(mask_rois, x, y, w, h, roi_expansion)

    # Remove color checker region
    if workspace.checker_coords is not None:
        c = workspace.checker_coords
        _fill_box(mask_rois, c["x1"], c["y1"], c["x2"] - c["x1"], c["y2"] - c["y1"], roi_expansion)

    return cv2.bitwise_and(mask, cv2.bitwise_not(mask_rois))


def build_fruit_mask(
    workspace: AnalysisWorkspace,
    *,
    stamp: bool,
    remove_roi: bool,
    roi_expansion: int,
    erosion_px: int,
    **mask_params) -> np.ndarray:
    """Build the fruit mask and apply reference removal and erosion."""

    # Prepare image for segmentation
    if stamp:
        img = 255 - workspace.img[..., ::-1]
    else:
        img = cv2.cvtColor(workspace.img[..., ::-1], cv2.COLOR_RGB2HSV)

    # Generate the base mask
    mask = create_mask(img_hsv=img, plot=False, **mask_params)

    # Remove reference regions
    if remove_roi:
        mask = remove_reference_regions(mask=mask, workspace=workspace, roi_expansion=roi_expansion)

    # Apply erosion
    if erosion_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_px * 2 + 1, erosion_px * 2 + 1))
        mask = cv2.erode(mask, kernel, iterations=1)

    return mask

def print_detection_summary(
    n_fruits: int,
    parameters: dict) -> None:
    """Print the number of detected fruits and detection parameters."""

    print("\n" + "=" * 37)
    print(
        f"        . ݁₊ ⊹ . ݁ ⟡ ݁ Detected fruits: "
        f"{n_fruits} ⟡ ݁ . ⊹ ₊ ݁.")
    print("\n > Parameters used:")
    for name, value in parameters.items():
        if value is not None:
            print(f"        - {name}: {value}")

    print("=" * 37)

def validate_locule_mask_inputs(workspace) -> None:
    """Validate inputs required for locule mask generation."""

    if workspace.mask_fruit is None:
        raise ValueError("No mask available. Run generate_fruit_mask() first.")

    if workspace.l_transformed is None:
        raise ValueError(
            "Locule contrast not initialized. Run enhance_locule_contrast() first "
            "(use contrast_method = 'none' if no transformation is required)")

def build_locule_mask(
    workspace,
    *,
    otsu_offset=None,
    invert_locule=False,
    **mask_params):
    """Build the fused fruit-locule mask from validated inputs."""

    return create_mask_locules(
        l_transformed=workspace.l_transformed,
        fruit_mask=workspace.mask_fruit,
        use_otsu=otsu_offset is not None,
        otsu_offset=otsu_offset,
        invert_locules=invert_locule,
        **mask_params)
