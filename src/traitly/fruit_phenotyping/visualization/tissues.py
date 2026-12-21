# traitly/fruit_phenotyping/visualization/tissues.py

# Standard
from typing import Dict, Tuple, Optional

# Third party
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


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
        "outer_pericarp": (255, 200, 0, 100),
        "internal_pericarp": (255, 100, 100, 100),
        "locules": (100, 200, 255, 150),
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
                    overlay_display[:, :, c][mask] = (overlay_display[:, :, c][mask] * (1.0 - alpha) + color_rgb[c] * alpha)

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
