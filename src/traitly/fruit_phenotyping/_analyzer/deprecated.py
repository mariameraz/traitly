"""
Compatibility helpers for deprecated fruit analyzer methods.
"""
import copy
import warnings

from .references import resolve_label, resolve_scale
from ...batch.helpers import _config_from_json

def legacy_setup_measurements(
    analyzer,
    *,
    plot=False,
    font_size=3,
    confidence=0.6,
    detect_label=False,
    verbose=True,
    plot_size=(5, 5),
    language_label=None,
    width_cm=None,
    length_cm=None,
    diameter_cm=None,
    gpu=False,
    skip_qr=False,
    skip_yolo=False) -> None:
    """Execute the legacy measurement setup workflow."""

    if analyzer.workspace.img is None:
        raise ValueError("No image loaded. Run load_img() first.")

    # Label detection
    analyzer.label_text = resolve_label(
        workspace=analyzer.workspace,
        detect_text=detect_label,
        languages=language_label,
        gpu=gpu,
        skip_qr=skip_qr,
        known_text=analyzer.label_text,
        verbose=verbose,
        deprecated=True,
    )

    # Spatial calibration
    analyzer.px_per_cm, analyzer._img_copy = resolve_scale(
        workspace=analyzer.workspace,
        width_cm=width_cm,
        length_cm=length_cm,
        diameter_cm=diameter_cm,
        fixed_px_per_cm=None,
        skip_yolo=skip_yolo,
        confidence=confidence,
        font_size=font_size,
        verbose=verbose,
        plot=plot,
        plot_size=plot_size)

_COMMON_BATCH_OPTIONS = {
    "detect_label_params": (
        "skip_qr",
        "detect_text"),
    "calibration_params": (
        "width_cm",
        "length_cm",
        "diameter_cm",
        "skip_yolo",
        "confidence"),
    "detect_color_checker_params": (
        "detect_color_checker",
    ),
    "generate_fruit_mask_params": (
        "stamp",
        "lower_hsv",
        "upper_hsv",
        "n_iteration",
        "kernel_blur",
        "kernel_open",
        "kernel_close",
        "canny_min",
        "canny_max",
        "remove_roi",
        "roi_expansion",
        "background_color",
        "fill_holes",
        "apply_convex_hull",
        "erosion_px"),
    "detect_fruits_params": (
        "min_fruit_area",
        "max_fruit_area",
        "min_fruit_circularity",
        "rescale_factor"),
    "analyze_morphology_params": (
        "contour_mode",
        "epsilon",
        "font_size",
        "font_thickness",
        "font_color",
        "label_position",
        "label_color",
        "pericarp_ext_color",
        "pericarp_ext_thickness"),
    "analyze_color_params": (
        "stat",
        "color_space",
        "label_opacity",
        "get_color_histogram"),
}

_INTERNAL_BATCH_OPTIONS = {
    "enhance_locule_contrast_params": (
        "contrast_method",
        "gamma",
        "gain",
        "cutoff",
        "c",
        "clip_limit",
        "tile_grid_size"),
    "generate_locule_mask_params": (
        "thresh_min",
        "invert_locule"),
    "detect_fruits_params": (
        "min_locule_area",
        "min_locule_per_fruit"),
    "analyze_morphology_params": (
        "max_locule_area",
        "num_rays",
        "centroid_fruit_color",
        "centroid_fruit_thickness",
        "pericarp_int_color",
        "pericarp_int_thickness",
        "locule_color",
        "locule_thickness",
        "centroid_locule_color",
        "centroid_locule_thickness",
        "dilation_factor"),
    "analyze_color_params": (
        "tissue",
        "dilation_factor",
        "pericarp_int_color",
        "pericarp_int_thickness"),
}

_INTERNAL_BATCH_ALIASES = {
    "enhance_locule_contrast_params": {
        "kernel_blur": "kernel_blur_contrast",
    },
    "generate_locule_mask_params": {
        "min_fruit_area": "min_fruit_area_locule",
        "kernel_close": "kernel_close_locule",
        "kernel_open": "kernel_open_locule",
    },
    "analyze_morphology_params": {
        "min_locule_area": "min_locule_area_morph",
    },
}

def legacy_analyze_folder(
    analyzer,
    params,
    *,
    include_internal_steps: bool) -> None:
    """Compatibility adapter for deprecated folder analysis."""

    from traitly.batch import BatchAnalyzer
    warnings.warn(
        "analyze_folder() is deprecated and will be removed in a future version. Use BatchAnalyzer instead.",
        DeprecationWarning, stacklevel=3)

    analyze_morphology = params["analyze_morphology"]
    analyze_color = params["analyze_color"]

    if not analyze_morphology and not analyze_color:
        raise ValueError(
            "analyze_color=False and analyze_morphology=False.\n"
            "analyze_folder() requires that at least one of them is True.")

    json_path = params["json_path"]
    config = copy.deepcopy(params["config"] or {})
    has_session = bool(json_path) or bool(config)

    _config_from_json(json_path, config)

    prepare_config = getattr(type(analyzer),"prepare_batch_config", None)

    if prepare_config is not None:
        config = prepare_config(config, has_session=has_session)

    def apply_options(options):
        for section, keys in options.items():
            overrides = {key: params[key] for key in keys if params.get(key) is not None}

            if overrides:
                config.setdefault(section, {}).update(overrides)

    apply_options(_COMMON_BATCH_OPTIONS)

    if include_internal_steps:
        apply_options(_INTERNAL_BATCH_OPTIONS)

        for section, mapping in _INTERNAL_BATCH_ALIASES.items():
            overrides = {
                target: params[source]
                for target, source in mapping.items()
                if params.get(source) is not None
            }

            if overrides:
                config.setdefault(section, {}).update(overrides)

    # Preserve the parameter state of the legacy analyzer.
    for title in analyzer._parameters._get_sections():

        key = f"{title.lower()}_params"
        value = config.get(key)

        if isinstance(value, dict) and value:
            setattr(analyzer._parameters, key, value)

    batch = BatchAnalyzer(path=analyzer.input_path, analyzer_cls=type(analyzer))

    batch._run_prepared(
        config=config,
        json_path=json_path,
        analysis_options={
            "analyze_morphology": analyze_morphology,
            "analyze_color": analyze_color},
        output_path=params["output_path"],
        num_workers=params["num_cores"],
        save_images=True,
        verbose=params["verbose"])
