# ============================================================================
# STANDARD LIBRARY
# ============================================================================
import os
import warnings
from pathlib import Path
from typing import Optional, Tuple

# ============================================================================
# THIRD-PARTY IMPORTS
# ============================================================================
import cv2
import matplotlib.pyplot as plt

# ============================================================================
# INTERNAL IMPORTS
# ============================================================================
from .segmentation import build_fruit_mask, print_detection_summary
from .references import resolve_label, resolve_scale, resolve_color_checker
from .workspace import AnalysisWorkspace
from .deprecated import legacy_setup_measurements
from .interactive import edit_workspace_mask
from .pipeline import run_image_pipeline
from ..analysis_parameters import FruitAnalyzerParameters
from ..segmentation.mask import find_fruits, generate_scatter_plot
from ..visualization.detections import plot_detections
from ...utils.basic_functions import detect_img_name, load_img
from ...utils import _save_parameters
from ...utils.validation import _validate_color_image, _validate_img_suffix, _validate_path_exists
from traitly.batch.structures import ImageAnalysisResult


class _BaseFruitAnalyzer:
    """
    Core base processing shared with FruitInternalAnalyzer y FruitExternalAnalyzer.

    Save all the process outputs (image, mask, contour maps) in :attr:`workspace`, and
    each method here also read results from the previous step.
    """
    _parameters_cls = FruitAnalyzerParameters

    def __init__(self, path: str) -> None:
        self.input_path = os.path.abspath(path)
        _validate_path_exists(self.input_path)
        self._is_directory = os.path.isdir(self.input_path)

        self.workspace = AnalysisWorkspace()
        self._parameters = self._parameters_cls()
        self._record_analysis_parameters_saved = True
        self._annotate = True

        self.px_per_cm = None
        self.label_text = None
        self._img_copy = None
        self._color_charts = None

        self.results = None

    def load_image(
        self,
        plot: bool = True,
        plot_size: Tuple[int, int] = (5, 5),
        show_axis: bool = False,
        x: Optional[int] = None,
        y: Optional[int] = None,
        w: Optional[int] = None,
        h: Optional[int] = None) -> None:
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
            x=x, y=y, w=w, h=h)

        _validate_color_image(img)

        self.workspace.img = img
        self.workspace.img_shape = img.shape[:2]
        self.workspace.img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        self.workspace.img_name = detect_img_name(self.input_path)

        # Keep input_path param record out of if_._record_analysis_parameters_saved condition,
        # we always need this info available for session report in batch mode
        self._parameters.record_input(self.input_path)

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
        erosion_px: int = 0) -> None:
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
        # Validate image
        if self.workspace.img is None:
            raise ValueError("No image loaded. Run load_image() first.")

        # Record analysis parameters
        if self._record_analysis_parameters_saved:
            self._parameters.record_fruit_mask(locals())

        # Generate fruit mask
        self.workspace.mask_fruit = build_fruit_mask(
            workspace=self.workspace,
            stamp=stamp,
            remove_roi=remove_roi,
            roi_expansion=roi_expansion,
            erosion_px=erosion_px,
            n_iteration=n_iteration,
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
            invert=invert)

        # Display mask
        if plot:
            plt.figure(figsize=plot_size)
            plt.imshow(self.workspace.mask_fruit, cmap="gray")
            plt.axis("off")
            plt.show()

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
        rescale_factor: Optional[float] = None) -> None:
        """
        Detect individual fruits and their locules from the binary mask.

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

        # Detect fruits and locules
        self.workspace.contours, self.workspace.fruit_locule_map = (
            find_fruits(
                self.workspace.active_mask,
                min_fruit_area=min_fruit_area,
                max_fruit_area=max_fruit_area,
                min_circularity=min_fruit_circularity,
                min_locule_area=min_locule_area,
                min_locules_per_fruit=min_locule_per_fruit,
                rescale_factor=rescale_factor))

        # Detection summary
        if verbose:
            print_detection_summary(
                n_fruits=len(self.workspace.fruit_locule_map or {}),
                parameters={
                    "min_fruit_circularity": min_fruit_circularity,
                    "min_locule_area": min_locule_area,
                    "min_locule_per_fruit": min_locule_per_fruit,
                    "min_fruit_area": min_fruit_area,
                    "max_fruit_area": max_fruit_area
                },
            )

        # Update dilation factor
        if dilation_factor is not None:
            self.workspace.dilation_factor = dilation_factor

        # Display detected fruits
        if plot and self.workspace.fruit_locule_map is not None:
            plot_detections(
                img_rgb=self.workspace.img[..., ::-1],
                contours=self.workspace.contours,
                fruit_locule_map=self.workspace.fruit_locule_map,
                img_shape=self.workspace.img_shape,
                plot_size=plot_size,
                contour_color=contour_color,
                contour_thickness=contour_thickness,
                locule_color=locule_color,
                locule_thickness=locule_thickness,
                pericarp_int_color=pericarp_int_color,
                pericarp_int_thickness=pericarp_int_thickness,
                dilation_factor=self.workspace.dilation_factor)

    def detect_label(
        self,
        detect_text=False,
        language_label=["es", "en"],
        skip_qr=False,
        gpu=False,
        verbose=True) -> None:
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
        px_per_cm=None) -> None:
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

    def setup_measurements(
        self,
        plot=False,
        font_size=3,
        confidence=0.6,
        detect_label=False,
        verbose=True,
        plot_size=(5, 5),
        language_label=["es", "en"],
        width_cm=None,
        length_cm=None,
        diameter_cm=None,
        gpu=False,
        skip_qr=False,
        skip_yolo=False) -> None:
        """
        .. deprecated:: 0.4.0
            Use :meth:`detect_label` and :meth:`calibration` instead.
        """
        warnings.warn(
            "°‧ 𓆝 𓆟 𓆞 ·｡ setup_measurements() is deprecated "
            "and will be removed in a future version  °‧ 𓆝 𓆟 𓆞 ·｡ . "
            "Use detect_label() and calibration() instead.",
            DeprecationWarning, stacklevel=2)

        legacy_setup_measurements(
            analyzer=self,
            plot=plot,
            font_size=font_size,
            confidence=confidence,
            detect_label=detect_label,
            verbose=verbose,
            plot_size=plot_size,
            language_label=language_label,
            width_cm=width_cm,
            length_cm=length_cm,
            diameter_cm=diameter_cm,
            gpu=gpu,
            skip_qr=skip_qr,
            skip_yolo=skip_yolo)

    def edit_mask(self, verbose: bool = True) -> None:
        """Interactively edit the active segmentation mask."""
        edit_workspace_mask(self.workspace, verbose=verbose)

    def generate_color_scatterplot(
        self,
        sample_size: int = 10000,
        plot_size: Tuple[int, int] = (18, 5)) -> None:
        """
        Display a scatterplot of pixel colors in HSV space.

        Parameters
        ----------
        sample_size : int, optional
            Number of pixels to sample for the plot. Must be a positive integer. Default is 10000.
        plot_size : tuple of int, optional
            Figure size ``(width, height)`` for the scatterplot. Default is (18, 5).

        Raises
        ------
        ValueError
            If no image is loaded or ``sample_size`` is not a positive integer.
        """
        if self.workspace.img is None:
            raise ValueError("No image loaded. Run load_img() first.")
        if isinstance(sample_size, float) or sample_size < 1:
            raise ValueError(f"Invalid sample_size: {sample_size}. Sample size must be an integer > 0.")

        generate_scatter_plot(
            img_hsv=self.workspace.img_hsv, img_rgb=self.workspace.img[..., ::-1],
            sample_size=sample_size, plot_size=plot_size)

        return None

    def process_batch_image(
        self,
        *,
        config=None,
        annotate: bool = True,
        analyze_morphology: bool = True,
        analyze_color: bool = True) -> ImageAnalysisResult:
        """Adapt fruit analysis results to the general batch interface."""

        if not analyze_morphology and not analyze_color:
            raise ValueError("At least one analysis must be enabled.")

        previous_annotate = self._annotate
        previous_record = self._record_analysis_parameters_saved

        self._annotate = annotate
        self._record_analysis_parameters_saved = False

        try:
            (df_morph, df_color, error, n_fruits, annotated_img) = run_image_pipeline(
                analyzer=self,
                config=config,
                include_internal_steps=self._include_internal_steps,
                analyze_morphology=analyze_morphology,
                analyze_color=analyze_color,
                save_image=False)

            tables = {}

            if df_morph is not None:
                tables["morphology_results"] = df_morph

            if df_color is not None:
                tables["color_results"] = df_color

            return ImageAnalysisResult(
                tables=tables,
                counts={"fruits": n_fruits},
                annotated_image=annotated_img if annotate else None,
                error=error["status"] if error else None)

        finally:
            self._annotate = previous_annotate
            self._record_analysis_parameters_saved = previous_record
