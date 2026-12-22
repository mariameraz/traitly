# ============================================================================
# STANDARD LIBRARY
# ============================================================================
import os
from pathlib import Path
from typing import Optional, Tuple

# ============================================================================
# THIRD-PARTY IMPORTS
# ============================================================================
import cv2
import matplotlib.pyplot as plt
import numpy as np

# ============================================================================
# INTERNAL IMPORTS
# ============================================================================
from traitly.fruit_phenotyping.analysis_parameters import FruitAnalyzerParameters
from traitly.fruit_phenotyping.segmentation.mask import create_mask, find_fruits
from traitly.utils.basic_functions import detect_img_name, load_img
from traitly.utils import _save_parameters
from traitly.utils.validation import (
    _validate_color_image,
    _validate_img_suffix,
    _validate_path_exists,
)

from .references import resolve_label, resolve_scale, resolve_color_checker
from .helpers import _fill_box, draw_detections
from .workspace import AnalysisWorkspace


class _BaseFruitAnalyzer:
    """
    Core base processing shared with FruitInternalAnalyzer y FruitExternalAnalyzer.

    Save all the process outputs (image, mask, contour maps) in :attr:`workspace`, and
    each method here also read results from the previous step.
    """

    def __init__(self, path: str) -> None:
        self.input_path = os.path.abspath(path)
        _validate_path_exists(self.input_path)
        self._is_directory = os.path.isdir(self.input_path)

        self.workspace = AnalysisWorkspace()
        self._parameters = FruitAnalyzerParameters()
        self._record_analysis_parameters_saved = True
        self._annotate = True

        self.px_per_cm = None
        self.label_text = None
        self._img_copy = None
        self._color_charts = None

    ##########################################################################################
    ## Load and display an image
    ##########################################################################################
    def load_image(
        self,
        plot: bool = True,
        plot_size: Tuple[int, int] = (5, 5),
        show_axis: bool = False,
        x: Optional[int] = None,
        y: Optional[int] = None,
        w: Optional[int] = None,
        h: Optional[int] = None,
    ) -> None:
        """
        Load the image from :attr:`input_path` and prepare its representations.

        Delegates to :func:`~traitly.utils.basic_functions.load_img` and
        populates ``state.img``, ``state.img_hsv``, ``state.img_shape`` and
        ``state.img_name``.

        Parameters
        ----------
        plot : bool, optional
            If True, display the loaded image. Default is True.
        plot_size : tuple of int, optional
            Figure size ``(width, height)`` for the plot. Default is (5, 5).
        show_axis : bool, optional
            If True, display axis ticks and labels on the plot. Default is False.
        x, y, w, h : int, optional
            Crop region: left and top pixel coordinates, width and height.

        Raises
        ------
        ValueError
            If the file extension is unsupported or the image failed to load.
        """
        if not self.input_path:
            raise ValueError("input_path is not set.")

        _validate_img_suffix(Path(self.input_path))

        if self._record_analysis_parameters_saved:
            self._parameters.input_params = {"input_path": self.input_path}

        img = load_img(
            self.input_path,
            plot=plot,
            plot_size=plot_size,
            show_axis=show_axis,
            x=x,
            y=y,
            w=w,
            h=h,
        )
        _validate_color_image(img)

        self.workspace.img = img
        self.workspace.img_shape = img.shape[:2]
        self.workspace.img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        self.workspace.img_name = detect_img_name(self.input_path)

        # Keep input_path param record out of if_._record_analysis_parameters_saved condition,
        # we always need this info available for session report in batch mode
        self._parameters.record_input(self.input_path)

    ##########################################################################################
    # Create a binary mask for fruits
    ##########################################################################################
    def generate_fruit_mask(
        self,
        plot: bool = True,
        plot_size: Tuple[int, int] = (5, 5),
        stamp: bool = False,
        lower_hsv: Optional[Tuple[int, int, int]] = None,
        upper_hsv: Optional[Tuple[int, int, int]] = None,
        invert: bool = True,
        n_iteration: int = 1,
        kernel_blur: Optional[int] = None,
        kernel_open: Optional[int] = None,
        kernel_close: Optional[int] = None,
        canny_min: Optional[int] = None,
        canny_max: Optional[int] = None,
        remove_roi: bool = True,
        roi_expansion: int = 0,
        background_color: Optional[str] = None,
        fill_holes: bool = False,
        fill_noise: Optional[int] = None,
        apply_convex_hull: bool = False,
        erosion_px: int = 0,
    ) -> None:
        """
        Generate a binary mask segmenting fruits from the background.

        Delegates to :func:`~traitly.fruit_phenotyping.segmentation.mask.create_mask`, then
        optionally removes the label, size-reference and color-checker regions
        and erodes the result. Populates ``state.mask_fruit``.

        Raises
        ------
        ValueError
            If no image has been loaded.
        """
        if self.workspace.img is None:
            raise ValueError("No image loaded. Run load_image() first.")

        if self._record_analysis_parameters_saved:
            self._parameters.record_fruit_mask(locals())

        if stamp:
            img = 255 - self.workspace.img[..., ::-1]
        else:
            img = cv2.cvtColor(self.workspace.img[..., ::-1], cv2.COLOR_RGB2HSV)

        # Base mask
        mask = create_mask(
            img_hsv=img,
            n_iteration=n_iteration,
            plot=False,
            plot_size=plot_size,
            kernel_blur=kernel_blur,
            kernel_open=kernel_open,
            kernel_close=kernel_close,
            canny_max=canny_max,
            canny_min=canny_min,
            lower_hsv=lower_hsv,
            upper_hsv=upper_hsv,
            background_color=background_color,
            fill_holes=fill_holes,
            apply_convex_hull=apply_convex_hull,
            fill_noise=fill_noise,
            invert=invert,
        )

        # Remove label, size reference and color checker from the mask
        if remove_roi:
            mask_rois = np.zeros_like(mask)

            for box in self.workspace.label_roi or []:
                _fill_box(mask_rois, box["x"], box["y"], box["width"], box["height"])

            for contour in self.workspace.ref_roi or []:
                x, y, w, h = cv2.boundingRect(contour)
                _fill_box(mask_rois, x, y, w, h, roi_expansion)

            if self.workspace.checker_coords is not None:
                c = self.workspace.checker_coords
                _fill_box(
                    mask_rois,
                    c["x1"], c["y1"], c["x2"] - c["x1"], c["y2"] - c["y1"],
                    roi_expansion)

            mask = cv2.bitwise_and(mask, cv2.bitwise_not(mask_rois))

        # Optional: apply erosion)
        if erosion_px > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (erosion_px * 2 + 1, erosion_px * 2 + 1)
            )
            mask = cv2.erode(mask, kernel, iterations=1)

        self.workspace.mask_fruit = mask

        if plot:
            plt.figure(figsize=plot_size)
            plt.imshow(mask, cmap="gray")
            plt.axis("off")
            plt.show()

    ##########################################################################################
    # Detect fruits on the mask
    ##########################################################################################
    def detect_fruits(
        self,
        min_fruit_circularity: float = 0.5,
        verbose: bool = True,
        min_locule_area: int = 50,
        min_locule_per_fruit: int = 1,
        min_fruit_area: int = 1000,
        max_fruit_area: Optional[int] = None,
        plot: bool = False,
        plot_size: Tuple[int, int] = (5, 5),
        contour_color: Tuple[int, int, int] = (0, 255, 0),
        locule_color: Tuple[int, int, int] = (255, 0, 255),
        locule_thickness: int = 2,
        contour_thickness: int = 2,
        pericarp_int_color: Tuple[int, int, int] = (93, 238, 255),
        pericarp_int_thickness: int = 2,
        dilation_factor: Optional[float] = None,
        rescale_factor: Optional[float] = None,
    ) -> None:
        """
        Detect individual fruits and their locules from the binary mask.

        Delegates to :func:`~traitly.fruit_phenotyping.segmentation.mask.find_fruits` using
        ``state.mask_locules`` when available, otherwise ``state.mask_fruit``.
        Populates ``state.contours`` and ``state.fruit_locule_map``.

        Parameters
        ----------
        min_fruit_circularity : float, optional
            Minimum circularity score in [0, 1] to accept a contour as a fruit.
            Default is 0.5.
        verbose : bool, optional
            If True, print a summary of detected fruits and parameters used.
            Default is True.
        min_locule_area : int, optional
            Minimum contour area in pixels to consider a region as a locule.
            Default is 50.
        min_locule_per_fruit : int, optional
            Minimum number of locules required to accept a fruit. Default is 1.
        min_fruit_area : int, optional
            Minimum contour area in pixels to accept a fruit. Default is 1000.
        max_fruit_area : int or None, optional
            Maximum contour area in pixels to accept a fruit. If None, no
            upper bound is applied. Default is None.
        plot : bool, optional
            If True, display the detected contours on the image. Default is False.
        plot_size : tuple of int, optional
            Figure size for the detection plot. Default is (5, 5).
        contour_color, locule_color, pericarp_int_color : tuple of int, optional
            Colors used when drawing fruit, locule and internal pericarp
            contours.
        contour_thickness, locule_thickness, pericarp_int_thickness : int, optional
            Line thickness for each kind of contour. Default is 2.
        dilation_factor : float or None, optional
            Dilation used to compute the internal pericarp contour. If given,
            it is stored in ``state.dilation_factor``.
        rescale_factor : float or None, optional
            Factor in (0, 1] to downscale the mask before detection. Area
            thresholds are adjusted automatically. Default is None.

        Raises
        ------
        ValueError
            If ``state.mask_fruit`` is not available.
        """
        if self.workspace.mask_fruit is None:
            raise ValueError("No mask available. Run generate_fruit_mask() first.")

        if self._record_analysis_parameters_saved:
            self._parameters.record_detect_fruits(locals())

        self.workspace.contours, self.workspace.fruit_locule_map = find_fruits(
            self.workspace.active_mask,
            min_fruit_area=min_fruit_area,
            max_fruit_area=max_fruit_area,
            min_circularity=min_fruit_circularity,
            min_locule_area=min_locule_area,
            min_locules_per_fruit=min_locule_per_fruit,
            rescale_factor=rescale_factor,
        )

        n_fruits = len(self.workspace.fruit_locule_map or {})

        if verbose:
            optional_config = {
                "min_fruit_area": min_fruit_area,
                "max_fruit_area": max_fruit_area,
            }
            print("\n" + "=" * 37)
            print(f"        . ݁₊ ⊹ . ݁ ⟡ ݁ Detected fruits: {n_fruits} ⟡ ݁ . ⊹ ₊ ݁.")
            print("\n > Parameters used:")
            print(f"        - min_fruit_circularity: {min_fruit_circularity}")
            print(f"        - min_locule_area: {min_locule_area}")
            print(f"        - min_locule_per_fruit: {min_locule_per_fruit}")

            for parameter, value in optional_config.items():
                if value is not None:
                    print(f"        - {parameter}: {value}")

            print("=" * 37)

        if dilation_factor is not None:
            self.workspace.dilation_factor = dilation_factor

        if plot and self.workspace.fruit_locule_map is not None:
            img_drawn = draw_detections(
                self.workspace.img[..., ::-1],
                self.workspace.contours,
                self.workspace.fruit_locule_map,
                self.workspace.img_shape,
                contour_color=contour_color,
                contour_thickness=contour_thickness,
                locule_color=locule_color,
                locule_thickness=locule_thickness,
                pericarp_int_color=pericarp_int_color,
                pericarp_int_thickness=pericarp_int_thickness,
                dilation_factor=self.workspace.dilation_factor,
            )

            # Adjust fontsize according with plot size
            fontsize = 6 + plot_size[0]

            plt.figure(figsize=plot_size)
            plt.imshow(img_drawn)
            plt.axis("off")
            plt.title(f"Fruits: {n_fruits}", fontsize=fontsize)
            plt.show()

    def find_label(
        self,
        detect_text=False,
        language_label=["es", "en"],
        skip_qr=False,
        gpu=False,
        verbose=True,
    ) -> None:
        """Detect the label ROI and optionally extract its text."""

        if self.workspace.img is None:
            raise ValueError("No image loaded. Run load_image() first.")

        if self._record_analysis_parameters_saved:
            self._parameters.record_label(locals())

        self.label_text = resolve_label(
            workspace=self.workspace,
            detect_text=detect_text,
            languages=language_label,
            gpu=gpu,
            skip_qr=skip_qr,
            known_text=self.label_text,
            verbose=verbose)

    def calibration(
        self,
        plot=False,
        plot_size=(5, 5),
        font_size=3,
        confidence=0.6,
        verbose=True,
        width_cm=None,
        length_cm=None,
        diameter_cm=None,
        skip_yolo=False,
        px_per_cm=None,
    ) -> None:
        """Calculate the pixel-to-centimeter scale."""

        if self.workspace.img is None:
            raise ValueError(
                "No image loaded. Run load_image() first.")

        if self._record_analysis_parameters_saved:
            self._parameters.record_calibration(locals())

        self.px_per_cm, self._img_copy = resolve_scale(
            workspace=self.workspace,
            width_cm=width_cm,
            length_cm=length_cm,
            diameter_cm=diameter_cm,
            fixed_px_per_cm=px_per_cm,
            skip_yolo=skip_yolo,
            confidence=confidence,
            font_size=font_size,
            verbose=verbose,
            plot=plot,
            plot_size=plot_size)

    def detect_color_checker(
        self,
        plot: bool = False,
        plot_size: Tuple[int, int] = (5, 5),
        verbose: bool = True) -> None:
        """Detect a color checker reference in the image."""

        if self._record_analysis_parameters_saved:
            self._parameters.record_color_checker()

        self._color_charts = resolve_color_checker(
            workspace=self.workspace,
            annotated_img=self._img_copy,
            plot=plot,
            plot_size=plot_size,
            verbose=verbose)

    def save_parameters(self, output_path=None):
        """Save the recorded analysis parameters."""
        _save_parameters(
            self.input_path,
            self._parameters,
            output_path)
