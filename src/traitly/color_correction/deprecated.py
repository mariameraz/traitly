"""Compatibility helpers for deprecated color correction methods."""

import copy
import warnings

from ..batch.helpers import _config_from_json


def legacy_analyze_folder(
    analyzer,
    params) -> None:
    """Compatibility adapter for deprecated folder color correction."""

    from traitly.batch import BatchAnalyzer

    warnings.warn(
        "analyze_folder() is deprecated and will be removed in a future version."
        "Use BatchAnalyzer instead.", DeprecationWarning, stacklevel=3)

    # Prepare configuration
    json_path = params["json_path"]
    config = copy.deepcopy(params["config"] or {})

    _config_from_json(json_path, config)

    # Apply individual parameter overrides
    keys = (
        "degree",
        "num_components",
        "max_iterations",
        "scaler")

    overrides = {
        key: params[key]
        for key in keys
        if params.get(key) is not None}

    section = "apply_color_correction_params"

    if overrides:
        config.setdefault(section, {}).update(overrides)

    # Preserve the parameter state of the legacy analyzer
    if config.get(section):
        analyzer._parameters.apply_color_correction_params = (
            config[section])

    # Delegate batch processing
    batch = BatchAnalyzer(path=analyzer.input_path, analyzer_cls=type(analyzer))

    batch._run_prepared(
        config=config,
        json_path=json_path,
        analysis_options={
            "delta_e": params["delta_e"],
        },
        output_path=params["output_path"],
        num_workers=params["num_workers"],
        save_images=True,
        verbose=params["verbose"])
