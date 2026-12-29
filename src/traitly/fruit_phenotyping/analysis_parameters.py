# traitly/fruit_phenotyping/analysis_parameters.py
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from copy import deepcopy

from traitly.utils.session_report import AnalysisParameters

# Entire config sections that don't exist in the external pipeline
_INTERNAL_ONLY_SECTIONS = (
    "enhance_locule_contrast_params",
    "generate_locule_mask_params",
)

# Individual keys inside sections that only exist in FruitInternalAnalyzer
_INTERNAL_ONLY_PARAMS = {
    "detect_fruits_params": (
        "min_locule_area",
        "min_locule_per_fruit",
        "locule_thickness",
        "locule_color",
        "pericarp_int_color",
        "pericarp_int_thickness",
        "dilation_factor",
    ),
    "analyze_morphology_params": (
        "num_rays",
        "min_locule_area",
        "max_locule_area",
        "pericarp_int_color",
        "pericarp_int_thickness",
        "locule_color",
        "locule_thickness",
        "centroid_locule_color",
        "centroid_locule_thickness",
        "centroid_fruit_color",
        "centroid_fruit_thickness",
        "analyze_internal",
        "dilation_factor",
    ),
    "analyze_color_params": (
        "tissue",
        "locule_color",
        "locule_thickness",
        "pericarp_int_color",
        "pericarp_int_thickness",
        "dilation_factor",
    ),
}

def sanitize_external_config(
    config: Dict[str, Any]) -> Dict[str, Any]:
    """Remove parameters exclusive to internal fruit analysis."""
    config = deepcopy(config)

    for section in _INTERNAL_ONLY_SECTIONS:
        config.pop(section, None)

    for section, excluded_keys in _INTERNAL_ONLY_PARAMS.items():
        section_params = config.get(section)

        if section_params is not None:
            for key in excluded_keys:
                section_params.pop(key, None)

    return config

@dataclass
class FruitAnalyzerParameters(AnalysisParameters):
    load_image_params: Dict[str, Any] = field(default_factory=dict)
    detect_label_params: Dict[str, Any] = field(default_factory=dict)
    calibration_params: Dict[str, Any] = field(default_factory=dict)
    detect_color_checker_params: Dict[str, Any] = field(default_factory=dict)
    generate_fruit_mask_params: Dict[str, Any] = field(default_factory=dict)
    enhance_locule_contrast_params: Dict[str, Any] = field(default_factory=dict)
    generate_locule_mask_params: Dict[str, Any] = field(default_factory=dict)
    detect_fruits_params: Dict[str, Any] = field(default_factory=dict)
    analyze_morphology_params: Dict[str, Any] = field(default_factory=dict)
    analyze_color_params: Dict[str, Any] = field(default_factory=dict)

    _excluded_params = {}

    def _get_sections(self) -> Dict[str, Any]:
        return {
            "LOAD_IMAGE": self.load_image_params,
            "DETECT_LABEL": self.detect_label_params,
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

        metadata = self._select_params(params, "analyze_morphology_params", keys)

        if metadata["contour_mode"] != "approx":
            metadata["epsilon"] = None

        if "dilation_factor" not in self._excluded_params.get("analyze_morphology_params", ()):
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

        metadata = self._select_params(params, "analyze_color_params", keys)
        if "dilation_factor" not in self._excluded_params.get("analyze_color_params", ()):
            metadata["dilation_factor"] = dilation_factor

        self.analyze_color_params = metadata

    def record_label(self, params: Dict[str, Any]) -> None:
        """Record label detection parameters."""
        keys = ("detect_text", "language_label", "skip_qr", "gpu")

        self.detect_label_params.update({key: params[key] for key in keys})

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

        self.detect_fruits_params = self._select_params(params, "detect_fruits_params", keys)

    def _select_params(self, params, section, keys):
        """Select parameters applicable to the analyzer."""
        excluded = self._excluded_params.get(section, ())
        return {key: params[key] for key in keys if key not in excluded}

@dataclass
class ExternalFruitAnalyzerParameters(FruitAnalyzerParameters):
    """Parameters for external fruit analysis."""
    _excluded_params = _INTERNAL_ONLY_PARAMS

    def _get_sections(self):
        return {
            title: params
            for title, params in super()._get_sections().items()
            if f"{title.lower()}_params"
            not in _INTERNAL_ONLY_SECTIONS}

    def to_dict(self):
        return sanitize_external_config(super().to_dict())
