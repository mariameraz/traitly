import os

import pandas as pd

from traitly.utils.manage_params import _get_params, _clean_params


def run_locule_segmentation(analyzer, config) -> None:
    """Execute optional locule segmentation steps."""

    elc = _get_params(config, "enhance_locule_contrast_params")

    if not elc:
        return

    try:
        analyzer.enhance_locule_contrast(plot=False, **_clean_params(elc))
    except Exception as e:
        raise RuntimeError(f"[enhance_locule_contrast] {e}") from e

    glm = _get_params(config, "generate_locule_mask_params")

    if glm:
        try:
            analyzer.generate_locule_mask(plot=False, **_clean_params(glm))
        except Exception as e:
            raise RuntimeError(f"[generate_locule_mask] {e}") from e


def run_image_pipeline(
    analyzer,
    *,
    config=None,
    include_internal_steps: bool,
    analyze_morphology: bool = True,
    analyze_color: bool = True,
    save_image: bool = False,
    output_path=None,
):
    """Execute the analysis pipeline for a single image."""

    config = config or {}

    # Record info for the session/error reports
    error_dict = None
    n_fruits = 0
    df_morph = None
    df_color = None
    annotated_img = None

    try:
        # 1. Load image
        li = _get_params(config, "load_image_params")
        if li or analyzer.workspace.img is None:
            try:
                analyzer.load_image(plot=False, **_clean_params(li))
            except Exception as e:
                raise RuntimeError(f"[load_image] {e}") from e

        # 2. Optional: find label
        fl = _get_params(config, "detect_label_params")
        if fl:
            try:
                analyzer.detect_label(verbose=False, **_clean_params(fl))
            except Exception as e:
                raise RuntimeError(f"[detect_label] {e}") from e

        # 3. Optional: calibration
        cal = _get_params(config, "calibration_params")
        if cal:
            try:
                analyzer.calibration(verbose=False, **_clean_params(cal))
            except Exception as e:
                raise RuntimeError(f"[calibration] {e}") from e

        # 4. Optional: color checker
        cc = _get_params(config, "detect_color_checker_params")
        if cc:
            try:
                analyzer.detect_color_checker(plot=False, verbose=False)
            except Exception as e:
                raise RuntimeError(f"[detect_color_checker] {e}") from e

        # 5. Fruit segmentation
        try:
            analyzer.generate_fruit_mask(plot=False, **_clean_params(_get_params(config, "generate_fruit_mask_params")))
        except Exception as e:
            raise RuntimeError(f"[generate_fruit_mask] {e}") from e

        # 5.1. Optional: internal segmentation
        if include_internal_steps:
            run_locule_segmentation(analyzer, config)

        # 6. Fruit detection
        try:
            analyzer.detect_fruits(verbose=False, **_clean_params(_get_params(config, "detect_fruits_params")))
        except Exception as e:
            raise RuntimeError(f"[detect_fruits] {e}") from e

        if not analyzer.workspace.fruit_locule_map:
            raise RuntimeError("[detect_fruits] {No valid fruits detected in image}")

        n_fruits = len(analyzer.workspace.fruit_locule_map)

        # 7 Fruit analysis:
        # 7.1 Morphology analysis (if required)
        if analyze_morphology:
            try:
                analyzer.analyze_morphology(plot=False, display_table=False, **_clean_params(
                        _get_params(config, "analyze_morphology_params")))

                if (analyzer.results and analyzer.results.morphology_results is not None):
                    df_morph = (
                        analyzer.results.morphology_results
                        if isinstance(
                            analyzer.results.morphology_results,
                            pd.DataFrame)
                        else pd.DataFrame(
                            analyzer.results.morphology_results))

            except Exception as e:
                raise RuntimeError(f"[analyze_morphology] {e}") from e

        # 7.2 Color analysis (if required)
        if analyze_color:
            try:
                analyzer.analyze_color(display_table=False, **_clean_params(_get_params(config, "analyze_color_params")))

                if (analyzer.results and analyzer.results.color_results is not None):
                    df_color = (
                        analyzer.results.color_results
                        if isinstance(
                            analyzer.results.color_results,
                            pd.DataFrame)
                        else pd.DataFrame(
                            analyzer.results.color_results))

            except Exception as e:
                raise RuntimeError(f"[analyze_color] {e}") from e

        # 8. Results:
        # 8.1 Get annotated image
        if analyzer.results is not None:
            if analyze_morphology:
                annotated_img = analyzer.results.morphology_image
            else:
                annotated_img = analyzer.results.color_image

        # 8.2 Save annotated image
        if save_image and analyzer.results is not None:
            analyzer.results.save_img(output_path=output_path, verbose=False)

    except Exception as e:
        error_dict = {"filename": os.path.basename(analyzer.input_path), "status": str(e)}

    return df_morph, df_color, error_dict, n_fruits, annotated_img
