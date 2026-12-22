# traitly/fruit_phenotyping/analysis_parameters.py
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

from traitly.utils.session_report import AnalysisParameters

@dataclass
class FruitAnalyzerParameters(AnalysisParameters):
    load_image_params: Dict[str, Any] = field(default_factory=dict)
    find_label_params: Dict[str, Any] = field(default_factory=dict)
    calibration_params: Dict[str, Any] = field(default_factory=dict)
    detect_color_checker_params: Dict[str, Any] = field(default_factory=dict)
    generate_fruit_mask_params: Dict[str, Any] = field(default_factory=dict)
    enhance_locule_contrast_params: Dict[str, Any] = field(default_factory=dict)
    generate_locule_mask_params: Dict[str, Any] = field(default_factory=dict)
    detect_fruits_params: Dict[str, Any] = field(default_factory=dict)
    analyze_morphology_params: Dict[str, Any] = field(default_factory=dict)
    analyze_color_params: Dict[str, Any] = field(default_factory=dict)

    def _get_sections(self) -> Dict[str, Any]:
        return {
            "LOAD_IMAGE": self.load_image_params,
            "FIND_LABEL": self.find_label_params,
            "CALIBRATION": self.calibration_params,
            "DETECT_COLOR_CHECKER": self.detect_color_checker_params,
            "GENERATE_FRUIT_MASK": self.generate_fruit_mask_params,
            "ENHANCE_LOCULE_CONTRAST": self.enhance_locule_contrast_params,
            "GENERATE_LOCULE_MASK": self.generate_locule_mask_params,
            "DETECT_FRUITS": self.detect_fruits_params,
            "ANALYZE_MORPHOLOGY": self.analyze_morphology_params,
            "ANALYZE_COLOR": self.analyze_color_params,
        }

    def record_morphology(
        self,
        params: Dict[str, Any],
        *,
        dilation_factor: Optional[float]) -> None:
        """Record morphological analysis parameters."""

        keys = (
            "contour_mode",
            "epsilon",
            "min_locule_area",
            "max_locule_area",
            "num_rays",
            "font_size",
            "font_thickness",
            "font_color",
            "label_position",
            "label_color",
            "pericarp_int_color",
            "pericarp_int_thickness",
            "locule_color",
            "locule_thickness",
            "pericarp_ext_thickness",
            "pericarp_ext_color",
            "centroid_fruit_color",
            "centroid_fruit_thickness",
            "centroid_locule_color",
            "centroid_locule_thickness",
            "analyze_internal")

        metadata = {key: params[key] for key in keys}

        if metadata["contour_mode"] != "approx":
            metadata["epsilon"] = None

        metadata["dilation_factor"] = dilation_factor

        self.analyze_morphology_params = metadata

    def record_color(
        self,
        params: Dict[str, Any],
        *,
        dilation_factor: Optional[float]) -> None:
        """Record color analysis parameters."""

        keys = (
            "stat",
            "tissue",
            "color_space",
            "font_size",
            "font_thickness",
            "pericarp_ext_color",
            "pericarp_ext_thickness",
            "pericarp_int_color",
            "pericarp_int_thickness",
            "locule_thickness",
            "locule_color",
            "label_position",
            "font_color",
            "label_color",
            "label_opacity",
            "get_color_histogram",
            "dark_thresh")

        metadata = {key: params[key] for key in keys}
        metadata["dilation_factor"] = dilation_factor

        self.analyze_color_params = metadata

    def record_label(self, params: Dict[str, Any]) -> None:
        """Record label detection parameters."""
        keys = ("detect_text", "language_label", "skip_qr", "gpu")

        self.find_label_params.update({key: params[key] for key in keys})

    def record_calibration(self, params: Dict[str, Any]) -> None:
        """Record spatial calibration parameters."""
        keys = (
            "width_cm",
            "length_cm",
            "diameter_cm",
            "skip_yolo",
            "confidence",
            "font_size",
            "px_per_cm")

        self.calibration_params.update({key: params[key] for key in keys})

    def record_locule_contrast(self, params: Dict[str, Any],) -> None:
        """Record locule contrast enhancement parameters."""
        contrast_method = params["contrast_method"]
        clip_limit = params["clip_limit"]

        self.enhance_locule_contrast_params = {
            "contrast_method": contrast_method,
            "gamma": (params["gamma"] if contrast_method == "gamma" else None),
            "gain": (params["gain"] if contrast_method == "sigmoid" else None),
            "cutoff": (params["cutoff"] if contrast_method == "sigmoid" else None),
            "c": (params["c"] if contrast_method == "exponential" else None),
            "kernel_blur": params["kernel_blur"],
            "clip_limit": clip_limit,
            "tile_grid_size": (params["tile_grid_size"] if clip_limit else None),
        }

    def record_locule_mask(self, params: Dict[str, Any]) -> None:
        """Record locule segmentation parameters."""
        keys = (
            "thresh_min",
            "min_fruit_area",
            "min_locule_area",
            "kernel_close",
            "kernel_open",
            "kernel_blur",
            "erosion_px",
            "otsu_offset",
            "invert_locule")

        self.generate_locule_mask_params = {key: params[key] for key in keys}

    def record_color_checker(self) -> None:
        """Record color checker detection."""
        self.detect_color_checker_params = {"detect_color_checker": True}

    def record_load_image(self, params: Dict[str, Any]) -> None:
        """Record image loading and cropping parameters."""
        keys = ("x", "y", "w", "h")
        self.load_image_params = {
            key: params[key] for key in keys}

    def record_input(self, input_path: str) -> None:
        """Record the input image or directory path."""
        self.input_params = {"input_path": input_path}

    def record_fruit_mask(self, params: Dict[str, Any]) -> None:
        """Record fruit segmentation parameters."""
        keys = (
            "stamp",
            "lower_hsv",
            "upper_hsv",
            "background_color",
            "invert",
            "kernel_blur",
            "kernel_open",
            "kernel_close",
            "canny_min",
            "canny_max",
            "n_iteration",
            "fill_holes",
            "fill_noise",
            "apply_convex_hull",
            "roi_expansion",
            "remove_roi",
            "erosion_px")

        self.generate_fruit_mask_params = {key: params[key] for key in keys}

    def record_detect_fruits(self, params: Dict[str, Any]) -> None:
        """Record fruit and locule detection parameters."""

        keys = (
            "min_fruit_area",
            "max_fruit_area",
            "min_fruit_circularity",
            "min_locule_area",
            "min_locule_per_fruit",
            "rescale_factor")

        self.detect_fruits_params = {key: params[key] for key in keys}
