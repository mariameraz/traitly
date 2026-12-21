# traitly/fruit_phenotyping/color_analysis.py

"""
Color analysis tools for fruit phenotyping pipelines.

Provides functions to extract, normalize, and analyze color features
from fruit images across multiple color spaces (RGB, Lab, HSV, Grayscale).
Supports per-tissue analysis (total pericarp, outer pericarp, internal
pericarp, and locules), pixel-level histograms, and hue-based color
classification.
"""

# Standard
from typing import List, Dict, Tuple, Optional

# Third-party
import cv2
import numpy as np
from scipy.stats import circmean, circstd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

# Internal
from .segmentation.tissue_mask import TISSUES, build_fruit_tissue_masks
from traitly.color.features import (
    normalize_lab_values, normalize_hsv_values,
    circular_mean_and_std_hue, extract_color_features, _get_nan_color_dict)

########################################################
# Analyze color for all fruits in the fruit_locule_map #
########################################################

def analyze_all_fruits_color(img: np.ndarray,
                            mask: np.ndarray,
                            contours: List[np.ndarray],
                            fruit_locule_map: Dict[int, List[int]],
                            stat: str = 'mean',
                            tissue: str = 'all',
                            renumber: bool = True,
                            color_space: str = 'all',
                            dilation_factor: Optional[float] = None,
                            dark_threshold: int = 0,
                            inner_contours: Optional[Dict[int, Optional[np.ndarray]]] = None,
                    ) -> Dict[int, Dict[str, Dict[str, float]]]:
    """
    Analyze color features for all fruits in the fruit-locule map.

    Iterates over each fruit, crops it to its bounding box, builds
    tissue-specific masks, and extracts color features per tissue.

    Parameters
    ----------
    img : np.ndarray
        Input image in BGR format.
    mask : np.ndarray
        Binary segmentation mask where fruit pixels are > 0.
    contours : List[np.ndarray]
        List of all contours (fruits and locules).
    fruit_locule_map : Dict[int, List[int]]
        Mapping of fruit contour indices to their locule contour indices.
    stat : str, optional
        Summary statistic: ``'mean'`` or ``'median'``. Default is ``'mean'``.
    tissue : str, optional
        Tissues to analyze. Either ``'all'`` or a comma-separated subset of
        ``'total_pericarp'``, ``'outer_pericarp'``, ``'internal_pericarp'``,
        ``'locules'``. Default is ``'all'``.
    renumber : bool, optional
        If True, fruit IDs are renumbered from 1 to n. Default is True.
    color_space : str, optional
        Color spaces to compute. Either ``'all'`` or a comma-separated
        subset of ``'rgb'``, ``'lab'``, ``'hsv'``, ``'gray'``.
        Default is ``'all'``.

    Returns
    -------
    Dict[int, Dict[str, Dict[str, float]]]
        Nested dictionary keyed by fruit ID, then tissue name, then
        color feature name.

    Raises
    ------
    ValueError
        If ``contour_mode`` or ``tissue`` contains invalid entries.
    """

    tissue = tissue.lower().replace(' ', '')

    if tissue == 'all':
        tissues_to_extract = {'total_pericarp', 'outer_pericarp', 'internal_pericarp', 'locules'}
    else:
        tissues_to_extract = set(tissue.split(','))

    valid_tissues = {'total_pericarp', 'outer_pericarp', 'internal_pericarp', 'locules'}
    if not tissues_to_extract.issubset(valid_tissues):
        invalid = tissues_to_extract - valid_tissues
        raise ValueError(f"Invalid tissue: {invalid}. Valid options: {valid_tissues}")

    # Precalculate a 'nan' dictionary
    nan_dict = _get_nan_color_dict('mean' if stat == 'mean' else 'median')

    results = {}

    # For each fruit and its locules
    for sequential_id, (original_fruit_id, locule_indices) in enumerate(fruit_locule_map.items(), start=1):
        fruit_id = sequential_id if renumber else original_fruit_id

        if not 0 <= original_fruit_id < len(contours):
            results[fruit_id] = {
                t: nan_dict.copy() for t in TISSUES
                if t in tissues_to_extract}
            continue

        fruit_contour = contours[original_fruit_id]

        if fruit_contour is None or len(fruit_contour) == 0:
            results[fruit_id] = {
                t: nan_dict.copy() for t in TISSUES
                if t in tissues_to_extract}
            continue

        tissue_result = build_fruit_tissue_masks(
            mask=mask,
            contours=contours,
            fruit_id=original_fruit_id,
            locule_ids=locule_indices,
            tissues=tissues_to_extract,
            dilation_factor=dilation_factor)

        # Keep previously calculated cavity contours for annotation
        if inner_contours is not None:
            if tissues_to_extract & {"internal_pericarp", "outer_pericarp"}:
                inner_contours[original_fruit_id] = tissue_result.inner_contour

        x, y, w, h = tissue_result.bounding_box
        roi_raw = img[y:y+h, x:x+w]

        fruit_results = {}

        for tissue_name, tissue_mask in tissue_result.masks.items():
            if tissue_name == "locules" and not locule_indices:
                continue

            fruit_results[tissue_name] = (
                extract_color_features(
                    roi_raw, tissue_mask, stat, color_space,
                    dark_thresh=dark_threshold)
                if np.any(tissue_mask) else nan_dict.copy())

        results[fruit_id] = fruit_results

    return results

#############################################################
# Create masks for a single fruit and its different tissue #
#############################################################

def get_single_fruit_masks(img: np.ndarray,
                            mask: np.ndarray,
                            contours: List[np.ndarray],
                            fruit_locule_map: Dict[int, List[int]],
                            fruit_id: Optional[int] = None,
                            renumber: bool = True,
                            plot: bool = True,
                            plot_size: Tuple[int, int] = (7, 5),
                            overlay:bool = False,
                            margin: int = 5,
                            overlay_legend: bool = True,
                            only_fruit: bool = False,
                            dilation_factor: Optional[float] = None,
                            dark_thresh: Optional[int] = 0,
                        ) -> Dict[str, np.ndarray]:
    """
    Generate tissue masks for a single fruit cropped to its bounding box.

    Builds binary masks for each tissue region of the selected fruit and
    optionally visualizes them.

    Parameters
    ----------
    img : np.ndarray
        Input image in BGR format.
    mask : np.ndarray
        Binary segmentation mask where fruit pixels are white [255].
    contours : List[np.ndarray]
        List of all contours (fruits and locules).
    fruit_locule_map : Dict[int, List[int]]
        Mapping of fruit contour indices to their locule contour indices.
    fruit_id : int, optional
        ID of the fruit to analyze. If None, the first fruit with locules
        is selected automatically.
    renumber : bool, optional
        If True, fruit IDs are renumbered from 1 to n. Default is True.
    plot : bool, optional
        If True, display tissue masks. Default is True.
    plot_size : Tuple[int, int], optional
        Figure size for visualization. Default is (7, 5).
    overlay : bool, optional
        If True, display an overlay visualization instead of individual masks.
        Default is False.
    margin : int, optional
        Pixel margin to add around the fruit bounding box. Default is 5.
    overlay_legend : bool, optional
        If True, include a legend in the overlay plot. Default is True.
    only_fruit : bool, optional
        If True, display only the total pericarp mask. Default is False.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary containing masks and metadata with keys:
        ``'total_pericarp'``, ``'outer_pericarp'``, ``'internal_pericarp'``,
        ``'locules'``, ``'cropped_img'``, ``'bounding_box'``, ``'fruit_id'``.

    Raises
    ------
    ValueError
        If ``fruit_locule_map`` is empty, ``fruit_id`` is out of range,
        or no contour is found for the requested fruit.
    TypeError
        If ``fruit_id`` is not an integer.
    """

    if not fruit_locule_map:
        raise ValueError("No fruits found in the fruit_locule_map. Run detect_fruits() first.")

    if fruit_id is not None and not isinstance(fruit_id, int):
        raise TypeError(f"fruit_id: {fruit_id} must be an integer.")

    if renumber:
        if fruit_id is None:
            # Select the first fruit with locules, otherwise the first fruit
            fruit_id = next(
                (i for i, locs in enumerate(
                    fruit_locule_map.values(), start=1) if locs), 1)

        if not 1 <= fruit_id <= len(fruit_locule_map):
            raise ValueError(f"fruit_id: {fruit_id} should be between 1 and {len(fruit_locule_map)}")

        original_fruit_id = list(fruit_locule_map)[fruit_id - 1]

    else:
        if fruit_id is None:
            fruit_id = next(
                (idx for idx, locs in fruit_locule_map.items() if locs),
                next(iter(fruit_locule_map)))

        if fruit_id not in fruit_locule_map:
            raise ValueError(f"fruit_id: {fruit_id} not found.")

        original_fruit_id = fruit_id

    locule_indices = fruit_locule_map[original_fruit_id]

    tissue_result = build_fruit_tissue_masks(
        mask=mask,
        contours=contours,
        fruit_id=original_fruit_id,
        locule_ids=locule_indices,
        dilation_factor=dilation_factor,
        margin=margin)

    x, y, w, h = tissue_result.bounding_box

    masks = tissue_result.masks
    cropped_img = img[y:y+h, x:x+w]

    # Apply the same intensity threshold used for color extraction
    if dark_thresh is not None:
        gray_img = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
        excluded = gray_img <= dark_thresh

        for tissue_mask in masks.values():
            tissue_mask[excluded] = 0

    masks["cropped_img"] = cropped_img
    masks["bounding_box"] = tissue_result.bounding_box
    masks["fruit_id"] = fruit_id

    if plot:
        if overlay:
            visualize_single_fruit_overlay(masks=masks,
                                           plot_size=plot_size,
                                           overlay_legend = overlay_legend)
        else:
            visualize_single_fruit_masks(masks=masks,
                                         plot_size=plot_size,
                                         only_fruit = only_fruit)

    return masks

#################################################
# Visualize different tissues of a single fruit #
#################################################

def visualize_single_fruit_masks(masks: Dict[str, np.ndarray],
                                plot_size: Tuple[int, int] = (12, 4),
                                only_fruit: Optional[bool] = None
                                ):
    """
    Display individual binary masks for each tissue of a single fruit.

    Parameters
    ----------
    masks : Dict[str, np.ndarray]
        Dictionary of tissue masks as returned by :func:`get_single_fruit_masks`.
        Expected keys: ``'total_pericarp'``, ``'outer_pericarp'``,
        ``'internal_pericarp'``, ``'locules'``, ``'cropped_img'``.
    plot_size : Tuple[int, int], optional
        Figure size for the matplotlib plot. Default is (12, 4).
    only_fruit : bool, optional
        If True, display only the total pericarp mask alongside the
        original image. Default is None (show all tissues).
    """

    if only_fruit:
        tissue_display_names = {
        'total_pericarp': 'Total pericarp'
        }

        display_order = ['total_pericarp']

        valid_masks = [m for m in display_order if m in masks]

        if not valid_masks:
            print("There are no masks to display.")
            return

        n_masks = len(valid_masks)

        fig, axes = plt.subplots(1, n_masks + 1, figsize=plot_size)

        # Include a plot for the bgr image
        if n_masks + 1 == 1:
            axes = [axes]

        if 'cropped_img' in masks:
            fontsize = int(plot_size[0] * 1.3)
            fontsize = max(0.5, min(40, fontsize))

            cropped_img = masks['cropped_img']
            if cropped_img.ndim == 3 and cropped_img.shape[2] == 3:
                img_display = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
            else:
                img_display = cropped_img

            axes[0].imshow(img_display)
            axes[0].set_title('Original Fruit', fontweight='bold', fontsize=fontsize)
            axes[0].axis('off')

        for idx, mask_type in enumerate(valid_masks, 1):
            mask = masks[mask_type]
            axes[idx].imshow(mask, cmap='gray', interpolation = 'nearest')
            display_name = tissue_display_names.get(mask_type, mask_type.replace('_', ' ').title())
            axes[idx].set_title('Fruit Mask', fontweight='bold', fontsize=fontsize)
            axes[idx].axis('off')

        plt.tight_layout()
        plt.show()

    else:
        # Tissue names for visualization
        tissue_display_names = {
            'total_pericarp': 'Total pericarp',
            'outer_pericarp': 'Outer Pericarp',
            'internal_pericarp': 'Internal pericarp',
            'locules': 'Locules'
        }


        # Ensure plots are always shown in the same order
        display_order = ['total_pericarp', 'outer_pericarp', 'internal_pericarp', 'locules']

        valid_masks = [m for m in display_order if m in masks]

        if not valid_masks:
            print("There are no masks to display.")
            return

        n_masks = len(valid_masks)

        fig, axes = plt.subplots(1, n_masks + 1, figsize=plot_size)

        # Include a plot for the bgr image
        if n_masks + 1 == 1:
            axes = [axes]

        if 'cropped_img' in masks:
            fontsize = int(plot_size[0] * 1.3)
            fontsize = max(0.5, min(40, fontsize))

            cropped_img = masks['cropped_img']
            if cropped_img.ndim == 3 and cropped_img.shape[2] == 3:
                img_display = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
            else:
                img_display = cropped_img

            axes[0].imshow(img_display)
            axes[0].set_title('Original Fruit', fontweight='bold', fontsize=fontsize)
            axes[0].axis('off')

        for idx, mask_type in enumerate(valid_masks, 1):
            mask = masks[mask_type]
            axes[idx].imshow(mask, cmap='gray')
            display_name = tissue_display_names.get(mask_type, mask_type.replace('_', ' ').title())
            axes[idx].set_title(display_name, fontweight='bold', fontsize=fontsize)
            axes[idx].axis('off')

        plt.tight_layout()
        plt.show()

###########################################################
# Visualize different tissues overlying on a single fruit #
###########################################################

def visualize_single_fruit_overlay(masks: Dict[str, np.ndarray],
                                plot_size: Tuple[int, int] = (12, 4),
                                overlay_legend: bool = True
):
    """
    Display a color overlay of tissue masks on the cropped fruit image.

    Applies semi-transparent color overlays for each tissue region
    on top of the original fruit image using alpha blending.

    Parameters
    ----------
    masks : Dict[str, np.ndarray]
        Dictionary of tissue masks as returned by :func:`get_single_fruit_masks`.
        Must contain ``'cropped_img'``. Optional tissue keys:
        ``'outer_pericarp'``, ``'internal_pericarp'``, ``'locules'``.
    plot_size : Tuple[int, int], optional
        Figure size for the matplotlib plot. Default is (12, 4).
    overlay_legend : bool, optional
        If True, display a legend identifying tissue colors. Default is True.
    """

    if "cropped_img" not in masks:
        return

    cropped_img = masks["cropped_img"].copy()

    # Convert to RGB for plotting
    if cropped_img.ndim == 3:
        overlay_img = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
    else:
        overlay_img = cv2.cvtColor(cropped_img, cv2.COLOR_GRAY2RGB)

    # Tissue colors (RGBA) where A is 0-255 alpha
    tissue_colors = {
        "outer_pericarp": (255, 200, 0, 100),       # Yellow
        "internal_pericarp": (255, 100, 100, 100),  # Pink
        "locules": (100, 200, 255, 150),            # Blue
    }

    fig, axes = plt.subplots(1, 2, figsize=plot_size)

    fontsize = int(plot_size[0] * 1.3)

    axes[0].imshow(overlay_img)
    axes[0].set_title("Original Fruit", fontweight="bold", fontsize=fontsize)
    axes[0].axis("off")

    # Create overlay image (float in [0,1])
    overlay_display = overlay_img.astype(np.float32) / 255.0

    # Apply colored overlays
    for tissue, color in tissue_colors.items():
        if tissue in masks and masks[tissue] is not None and np.any(masks[tissue] > 0):
            mask = masks[tissue] > 0
            if mask.any():
                color_rgb = np.array(color[:3], dtype=np.float32) / 255.0
                alpha = float(color[3]) / 255.0

                # Alpha blend
                for c in range(3):
                    overlay_display[:, :, c][mask] = (
                        overlay_display[:, :, c][mask] * (1.0 - alpha)
                        + color_rgb[c] * alpha
                    )

    axes[1].imshow(overlay_display)
    axes[1].set_title("Tissue Overlay", fontweight="bold", fontsize=fontsize)
    axes[1].axis("off")

    # Legend if requested
    if overlay_legend:
        legend_elements = [
            Patch(
                facecolor=np.array(color[:3], dtype=np.float32) / 255.0,
                alpha=float(color[3]) / 255.0,
                label=tissue.replace("_", " ").title(),
            )
            for tissue, color in tissue_colors.items()
            if tissue in masks and masks[tissue] is not None and np.any(masks[tissue] > 0)
        ]

        if legend_elements:
            axes[1].legend(handles=legend_elements, loc="upper right", fontsize=fontsize)

    plt.tight_layout()
    plt.show()


########################################
# Create id annotations for each fruit #
########################################

def annotate_fruits_on_image(
                            img: np.ndarray,
                            contours: List[np.ndarray],
                            fruit_locule_map: Dict[int, List[int]],
                            renumber: bool = True,
                            color: Tuple[int, int, int] = (0, 255, 0),
                            thickness: int = 2,
                            font_scale: float = 0.6
                        ) -> np.ndarray:
    """
    Annotate an image with fruit IDs and bounding boxes.

    Parameters
    ----------
    img : np.ndarray
        Input image in BGR format.
    contours : List[np.ndarray]
        List of all contours (fruits and locules).
    fruit_locule_map : Dict[int, List[int]]
        Mapping of fruit contour indices to their locule contour indices.
    renumber : bool, optional
        If True, fruit IDs are renumbered from 1 to n. Default is True.
    color : Tuple[int, int, int], optional
        BGR color for bounding boxes and text. Default is green (0, 255, 0).
    thickness : int, optional
        Line thickness for bounding boxes. Default is 2.
    font_scale : float, optional
        Font scale for fruit ID labels. Default is 0.6.

    Returns
    -------
    np.ndarray
        Annotated copy of the input image in BGR format.
    """

    annotated = img.copy()

    if not fruit_locule_map:
        return annotated

    # Handle renumbering
    for sequential_id, original_fruit_id in enumerate(fruit_locule_map, start=1):
        fruit_id = sequential_id if renumber else original_fruit_id

        if original_fruit_id >= len(contours):
            continue

        contour = contours[original_fruit_id]
        if contour is None or len(contour) == 0:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # Draw bounding box
        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            color,
            thickness
        )

        # Text position (slightly above the box)
        text = f"Fruit {fruit_id}"
        text_x = x
        text_y = max(0, y - 8)

        cv2.putText(
            annotated,
            text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA
        )

    return annotated


############################################################
# Get pixel-level color histograms for all fruits       #
############################################################

def get_fruit_color_histograms(
    img: np.ndarray,
    hsv_img: Optional[np.ndarray],
    mask: np.ndarray,
    contours: List[np.ndarray],
    fruit_locule_map: Dict[int, List[int]],
    image_name: str = '',
    label: str = '',
    color_space: str = 'all',
    renumber: bool = True,
    dark_threshold: int = 0,
    normalize: bool = False
) -> List[Dict[str, float]]:
    """
    Create pixel-level color histograms for all fruits.

    For each fruit, extracts the pixel distribution across each color
    channel for the total pericarp region (or total fruit region if
    external analysis) only.

    Each bin in the histogram corresponds to one integer intensity value
    within the channel's valid range.

    Parameters
    ----------
    img : np.ndarray
        Input image in BGR format.
    hsv_img : np.ndarray or None
        Precomputed HSV image. If None, it is created internally.
    mask : np.ndarray
        Binary segmentation mask where fruit pixels are > 0.
    contours : List[np.ndarray]
        List of all contours (fruits and locules).
    fruit_locule_map : Dict[int, List[int]]
        Mapping of fruit contour indices to their locule contour indices.
    image_name : str, optional
        Image identifier included in each output row. Default is ``''``.
    label : str, optional
        Sample label included in each output row. Default is ``''``.
    color_space : str, optional
        Color spaces to include. Either ``'all'`` or a comma-separated
        subset of ``'rgb'``, ``'lab'``, ``'hsv'``, ``'gray'``.
        Default is ``'all'``.
    renumber : bool, optional
        If True, fruit IDs are renumbered from 1 to n. Default is True.
    dark_threshold : int, optional
        Grayscale intensity threshold below which pixels are excluded.
        Default is 0 (no exclusion).
    normalize : bool, optional
        If True, bin counts are divided by the total number of valid pixels.
        Default is False.

    Returns
    -------
    List[Dict[str, float]]
        One dictionary per fruit with keys ``'image_name'``, ``'label'``,
        ``'fruit_id'``, and one key per histogram bin (e.g., ``'R_0'``
        through ``'R_255'``). Returns NaN values for fruits with no
        valid pixels.

    Raises
    ------
    ValueError
        If ``color_space`` contains invalid entries.
    """

    # Validate color_space
    color_space = color_space.lower().replace(' ', '')
    spaces = {'rgb', 'lab', 'hsv', 'gray'} if color_space == 'all' else set(color_space.split(','))
    valid_spaces = {'rgb', 'lab', 'hsv', 'gray'}
    if not spaces.issubset(valid_spaces):
        raise ValueError(f"Invalid color_space: {spaces - valid_spaces}. Valid: {valid_spaces}")

    # Define histogram bins ranges per channel

    # For each entry return column_prefix, bin_start, bin_stop_inclusive (bin values are integers after rounding the normalized float pixels)
    channel_specs: Dict[str, Tuple[int, int]] = {}  # ch_name -> (min_val, max_val inclusive)

    if 'rgb'  in spaces:
        channel_specs.update({'R': (0, 255), 'G': (0, 255), 'B': (0, 255)})
    if 'lab'  in spaces:
        channel_specs.update({'L': (0, 100), 'a': (-128, 127), 'b': (-128, 127)})
    if 'hsv'  in spaces:
        channel_specs.update({'H': (0, 359), 'S': (0, 100), 'V': (0, 100)})
    if 'gray' in spaces:
        channel_specs['Gray'] = (0, 255)

    # Pre-build column names in a fixed order
    all_col_names: List[str] = [
        f'{ch}_{i}'
        for ch, (lo, hi) in channel_specs.items()
        for i in range(lo, hi + 1)
    ]

    def _nan_row(fruit_id: int) -> Dict:
        row = {'image_name': image_name, 'label': label, 'fruit_id': fruit_id}
        row.update({col: np.nan for col in all_col_names})
        return row

    def _hist_from_float(values: np.ndarray, lo: int, hi: int, n_pix: int) -> np.ndarray:
        """
        Round normalized float pixel values to int, clamp to [lo, hi],
        and return a count array of length (hi - lo + 1).
        Optionally divide by n_pix if normalize=True.
        """
        rounded = np.round(values).astype(np.int32)
        rounded = np.clip(rounded, lo, hi)
        # Shift so index 0 = lo
        shifted = rounded - lo
        n_bins = hi - lo + 1
        counts = np.bincount(shifted, minlength=n_bins).astype(np.float64)
        if normalize:
            counts /= n_pix
        return counts

    if hsv_img is None:
        hsv_image = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    else:
        hsv_image = hsv_img

    # Convert full image to each color space once
    gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lab_full  = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)  if 'lab' in spaces else None
    hsv_full  = hsv_image  if 'hsv' in spaces else None

    rows: List[Dict] = []

    for sequential_id, (original_fruit_id, locule_indices) in enumerate(
        fruit_locule_map.items(), start=1):

        fruit_id = sequential_id if renumber else original_fruit_id

        if not 0 <= original_fruit_id < len(contours):
            rows.append(_nan_row(fruit_id))
            continue

        fruit_contour = contours[original_fruit_id]

        if fruit_contour is None or len(fruit_contour) == 0:
            rows.append(_nan_row(fruit_id))
            continue

        tissue_result = build_fruit_tissue_masks(
            mask=mask,
            contours=contours,
            fruit_id=original_fruit_id,
            locule_ids=locule_indices,
            tissues=("total_pericarp",))

        x, y, w, h = tissue_result.bounding_box

        roi_img = img[y:y+h, x:x+w]
        roi_gray = gray_full[y:y+h, x:x+w]

        valid = ((tissue_result.masks["total_pericarp"] == 255) & (roi_gray > dark_threshold))

        if not np.any(valid):
            rows.append(_nan_row(fruit_id))
            continue

        n_pixels = int(valid.sum())
        row: Dict = {'image_name': image_name, 'label': label, 'fruit_id': fruit_id}

        # RGB
        if 'rgb' in spaces:
            bgr_roi = roi_img[valid]  # Nx3
            for ch_name, ch_idx in (('R', 2), ('G', 1), ('B', 0)):
                lo, hi = channel_specs[ch_name]
                counts = _hist_from_float(bgr_roi[:, ch_idx].astype(np.float32), lo, hi, n_pixels)
                for i, v in zip(range(lo, hi + 1), counts):
                    row[f'{ch_name}_{i}'] = float(v)

        # Lab
        if 'lab' in spaces:
            roi_lab = lab_full[y:y+h, x:x+w]
            l_raw = roi_lab[:, :, 0][valid]
            a_raw = roi_lab[:, :, 1][valid]
            b_raw = roi_lab[:, :, 2][valid]
            # Reuse existing normalization function
            l_norm, a_norm, b_norm = normalize_lab_values(l_raw, a_raw, b_raw)
            # L: 0-100, a/b: -128 to 127
            for ch_name, vals in (('L', l_norm), ('a', a_norm), ('b', b_norm)):
                lo, hi = channel_specs[ch_name]
                counts = _hist_from_float(vals, lo, hi, n_pixels)
                for i, v in zip(range(lo, hi + 1), counts):
                    row[f'{ch_name}_{i}'] = float(v)

        # HSV
        if 'hsv' in spaces:
            roi_hsv = hsv_full[y:y+h, x:x+w]
            h_raw = roi_hsv[:, :, 0][valid]
            s_raw = roi_hsv[:, :, 1][valid]
            v_raw = roi_hsv[:, :, 2][valid]
            # Reuse existing normalization: H→0-360, S/V→0-100
            h_norm, s_norm, v_norm = normalize_hsv_values(h_raw, s_raw, v_raw)
            for ch_name, vals in (('H', h_norm), ('S', s_norm), ('V', v_norm)):
                lo, hi = channel_specs[ch_name]
                counts = _hist_from_float(vals, lo, hi, n_pixels)
                for i, v in zip(range(lo, hi + 1), counts):
                    row[f'{ch_name}_{i}'] = float(v)

        # Gray
        if 'gray' in spaces:
            lo, hi = channel_specs['Gray']
            counts = _hist_from_float(roi_gray[valid].astype(np.float32), lo, hi, n_pixels)
            for i, v in zip(range(lo, hi + 1), counts):
                row[f'Gray_{i}'] = float(v)

        rows.append(row)

    return rows

# ============================================================================
# Calculate hue index for fruit color variation (red-yellow)
# ============================================================================

def calculate_hue_index(
    df: pd.DataFrame,
    red_hue_ranges: List[Tuple[int, int]] = [(0, 21), (250, 360)],
    yellow_hue_range: Tuple[int, int] = (40, 80),
    orange_hue_range: Optional[Tuple[int, int]] = (22, 39),
    homogeneity_threshold: float = 0.80,
) -> pd.DataFrame:
    """
    Calculate a red/yellow/orange color index per fruit from hue histograms.

    Classifies each fruit into a dominant color category based on the
    proportion of pixels falling within defined hue ranges. A fruit is
    labeled with its dominant color only if that color exceeds the
    homogeneity threshold; otherwise it is labeled ``'mixed'``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing hue histogram columns (``'H_0'`` through
        ``'H_359'``) as produced by :func:`get_fruit_color_histograms`.
    red_hue_ranges : List[Tuple[int, int]], optional
        List of (min, max) hue degree ranges considered red.
        Default is ``[(0, 21), (250, 360)]``.
    yellow_hue_range : Tuple[int, int], optional
        (min, max) hue degree range considered yellow. Default is ``(40, 80)``.
    orange_hue_range : Tuple[int, int] or None, optional
        (min, max) hue degree range considered orange. Set to None to
        disable orange classification. Default is ``(22, 39)``.
    homogeneity_threshold : float, optional
        Minimum dominant color ratio required to assign a single color
        category. Default is 0.80.

    Returns
    -------
    pd.DataFrame
        One row per fruit with columns: ``'image_name'``, ``'fruit_id'``,
        ``'red_pixels'``, ``'yellow_pixels'``, ``'orange_pixels'`` (if enabled),
        ``'total_hue_pixels'``, ``'red_ratio'``, ``'yellow_ratio'``,
        ``'orange_ratio'`` (if enabled), ``'color_homogeneity'``,
        ``'color_category'``, and ``'dominant_color'``.

    Raises
    ------
    ValueError
        If required hue histogram columns are missing from ``df``.
    """

    h_cols_all = [f'H_{i}' for i in range(360)]
    missing = [c for c in h_cols_all if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing Hue columns in DataFrame. "
            "Run analyze_color() with get_color_histogram=True and color_space='hsv' first."
        )

    # Build bin index sets
    red_bins = set()
    for lo, hi in red_hue_ranges:
        red_bins.update(range(lo, hi + 1))

    y_lo, y_hi = yellow_hue_range
    yellow_bins = set(range(y_lo, y_hi + 1))

    use_orange = orange_hue_range is not None
    if use_orange:
        o_lo, o_hi = orange_hue_range
        orange_bins = set(range(o_lo, o_hi + 1))
    else:
        orange_bins = set()

    red_cols    = [f'H_{i}' for i in sorted(red_bins)    if f'H_{i}' in df.columns]
    yellow_cols = [f'H_{i}' for i in sorted(yellow_bins) if f'H_{i}' in df.columns]
    orange_cols = [f'H_{i}' for i in sorted(orange_bins) if f'H_{i}' in df.columns]

    records = []
    for _, row in df.iterrows():
        red_px    = row[red_cols].sum()
        yellow_px = row[yellow_cols].sum()
        orange_px = row[orange_cols].sum() if use_orange else 0

        total_px = red_px + yellow_px + orange_px

        if total_px == 0:
            red_ratio         = np.nan
            yellow_ratio      = np.nan
            orange_ratio      = np.nan if use_orange else None
            color_homogeneity = np.nan
            color_category    = 'unknown'
        else:
            red_ratio    = red_px    / total_px
            yellow_ratio = yellow_px / total_px
            orange_ratio = orange_px / total_px if use_orange else None

            ratios = {'red': red_ratio, 'yellow': yellow_ratio}
            if use_orange:
                ratios['orange'] = orange_ratio

            color_homogeneity = float(max(ratios.values()))
            dominant = max(ratios, key=ratios.get)
            color_category = dominant if color_homogeneity >= homogeneity_threshold else 'mixed'
            dominant_color = dominant

        record = {
            'image_name':        row.get('image_name', ''),
            'fruit_id':          row['fruit_id'],
            'red_pixels':        int(red_px),
            'orange_pixels':     int(orange_px) if use_orange else None,
            'yellow_pixels':     int(yellow_px),
            'total_hue_pixels':  int(total_px),
            'red_ratio':         round(float(red_ratio),    4) if not np.isnan(red_ratio)    else np.nan,
            'orange_ratio':      round(float(orange_ratio), 4) if use_orange and not np.isnan(orange_ratio) else None,
            'yellow_ratio':      round(float(yellow_ratio), 4) if not np.isnan(yellow_ratio) else np.nan,
            'color_homogeneity': round(float(color_homogeneity), 4) if not np.isnan(color_homogeneity) else np.nan,
            'color_category':    color_category,
            'dominant_color':    dominant_color if total_px > 0 else 'unknown',
        }

        # Drop None columns when orange is disabled
        if not use_orange:
            record.pop('orange_pixels')
            record.pop('orange_ratio')

        records.append(record)

    return pd.DataFrame(records)
