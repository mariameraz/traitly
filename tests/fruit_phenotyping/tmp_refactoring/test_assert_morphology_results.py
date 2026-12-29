# tests/fruit_phenotyping/tmp_refactoring/test_assert_morphology_results.py

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from traitly.fruit_phenotyping import FruitInternalAnalyzer
from .helpers import inspect_numerical_differences

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent.parent / "data"

NEW_METADATA = {"image_width_px", "image_height_px", "cx_px"}

CONTOUR_MODES = ["raw", "hull", "approx", "ellipse", "circle"]

INVARIANT_TRAITS = [
    "fruit_solidity",
    "fruit_convexity"]

TRANSFORMED_TRAITS = [
    "fruit_area_cm2",
    "fruit_perimeter_cm",
    "fruit_circularity",
    "fruit_major_axis_cm",
    "fruit_minor_axis_cm",
    "fruit_box_length_cm",
    "fruit_box_width_cm",
    "fruit_aspect_ratio",
    "fruit_compactness"]

def assert_morphology_results_equal(baseline, current, rtol=1e-6, atol=1e-8):
    """
    Compare morphology results independently of column order,
    allowing additional image metadata and minor numerical differences across platforms.
    """
    assert current.columns.is_unique
    assert set(current.columns) == (set(baseline.columns) | NEW_METADATA)

    current = current.loc[:, baseline.columns]
    float_cols = baseline.select_dtypes(include="floating").columns
    other_cols = baseline.columns.difference(float_cols, sort=False)

    assert_frame_equal(baseline[other_cols], current[other_cols], check_exact=True)

    try:
        assert_frame_equal(baseline[float_cols], current[float_cols], check_exact=False, rtol=rtol, atol=atol)
    except AssertionError:
        inspect_numerical_differences(baseline, current, rtol=rtol, atol=atol)
        raise

@pytest.fixture(scope="module")
def contour_results(tmp_path_factory):
    """Generate morphology results for all contour modes."""
    output_dir = tmp_path_factory.mktemp("contour_results")
    results = {}

    for mode in CONTOUR_MODES:
        cran = FruitInternalAnalyzer(DATA_DIR / "internal" / "img_test_1.jpg")
        cran.load_image(plot=False)
        cran.detect_label(detect_text=True, verbose=False)
        cran.calibration(verbose=False)
        cran.generate_fruit_mask(plot=False)
        cran.detect_fruits(verbose=False)
        cran.analyze_morphology(display_table=False, plot=False, contour_mode=mode)
        cran.results.save_csv(output_path=output_dir, base_name=mode, verbose=False)
        results[mode] = pd.read_csv(output_dir / f"{mode}_morphology_results.csv")

    return results


@pytest.fixture(scope="module")
def dilation_results(tmp_path_factory):
    """Generate morphology results using the mask dilation method."""
    output_dir = tmp_path_factory.mktemp("dilation_results")
    cran = FruitInternalAnalyzer(DATA_DIR / "internal" / "img_test_1.jpg")
    cran.load_image(plot=False)
    cran.detect_label(detect_text=True, verbose=False)
    cran.calibration(verbose=False)
    cran.generate_fruit_mask(plot=False)
    cran.detect_fruits(verbose=False)
    cran.analyze_morphology(display_table=False, plot=False, contour_mode="raw", dilation_factor=0.4)
    cran.results.save_csv(output_path=output_dir, base_name="dilation", verbose=False)

    return pd.read_csv(output_dir / "dilation_morphology_results.csv")


@pytest.mark.parametrize("contour_mode", CONTOUR_MODES)
def test_internal_contour_modes(contour_mode, contour_results):
    """Verify that contour modes reproduce the baseline results."""
    baseline = pd.read_csv(BASE_DIR / f"old_{contour_mode}_morphology_results.csv")
    current = contour_results[contour_mode]

    assert_morphology_results_equal(baseline, current)


def test_internal_dilation_results(dilation_results):
    """Verify that mask dilation reproduces the baseline results."""
    baseline = pd.read_csv(BASE_DIR / "old_dilation_morphology_results.csv")

    # OpenCV uses platform-specific optimizations for some functions, including distanceTransform,
    # which may introduce minor differences in tissue boundaries (e.g., IPP is supported for x86-64 but not for ARM64).
    # Therefore, measurements of the same fruits may not be numerically identical across platforms.
    # In our reference image, the maximum difference in outer pericarp area between macOS and Ubuntu/Windows was ~0.14%.
    # For that reason, the difference tolerance is slightly higher in this test.
    assert_morphology_results_equal(baseline, dilation_results, rtol=1.5e-2, atol=1e-8)

@pytest.mark.parametrize("contour_mode", CONTOUR_MODES[1:])
def test_invariant_traits(contour_mode, contour_results):
    """Verify that invariant traits are preserved across contour modes."""
    baseline = contour_results["raw"].set_index("fruit_id")
    current = contour_results[contour_mode].set_index("fruit_id")

    assert_frame_equal(baseline[INVARIANT_TRAITS], current[INVARIANT_TRAITS], check_exact=True)


@pytest.mark.parametrize("mode_a, mode_b", list(combinations(CONTOUR_MODES, 2)))
def test_transformed_traits_differ(mode_a, mode_b, contour_results):
    """Verify that contour transformations affect morphological traits."""
    result_a = contour_results[mode_a].set_index("fruit_id")
    result_b = contour_results[mode_b].set_index("fruit_id")

    assert not result_a[TRANSFORMED_TRAITS].equals(result_b[TRANSFORMED_TRAITS]), f"Identical transformed traits for {mode_a} and {mode_b}"

def test_dilation_preserves_external_traits(
    contour_results,
    dilation_results,
):
    """Verify that dilation does not affect whole-fruit morphological traits."""
    baseline = contour_results["raw"].set_index("fruit_id")
    current = dilation_results.set_index("fruit_id")
    external_traits = INVARIANT_TRAITS + TRANSFORMED_TRAITS

    assert_frame_equal(baseline[external_traits], current[external_traits], check_exact=True)


def test_dilation_preserves_locule_area(contour_results, dilation_results):
    """Verify that dilation preserves locule area and circularity metrics."""
    baseline = contour_results["raw"].set_index("fruit_id")
    current = dilation_results.set_index("fruit_id")

    locule_traits = [
        "locules_total_area_cm2",
        "locules_mean_area_cm2",
        "locules_std_area_cm2",
        "locules_cv_area",
        "locules_mean_circularity",
        "locules_std_circularity",
        "locules_cv_circularity",
    ]

    assert_frame_equal(baseline[locule_traits], current[locule_traits], check_exact=True)


def test_dilation_changes_internal_cavity_area(contour_results, dilation_results):
    """Verify that internal contour generation affects cavity area."""
    baseline = contour_results["raw"].set_index("fruit_id")
    current = dilation_results.set_index("fruit_id")

    # Both methods should produce different internal cavity
    # areas for at least one fruit in this reference image.
    assert not baseline["internal_cavity_area_cm2"].equals(current["internal_cavity_area_cm2"])


@pytest.mark.parametrize("contour_mode", CONTOUR_MODES)
def test_image_dimensions(contour_mode, contour_results):
    """Verify consistent image dimensions and valid centroid coordinates."""
    current = contour_results[contour_mode]

    # All fruits belong to the same image
    assert current["image_width_px"].nunique() == 1
    assert current["image_height_px"].nunique() == 1

    # Image dimensions must be positive
    assert (current["image_width_px"] > 0).all()
    assert (current["image_height_px"] > 0).all()

    # Centroids must lie within the image boundaries
    assert (current["cx_px"] >= 0).all()
    assert (current["cy_px"] >= 0).all()

    assert (current["cx_px"] < current["image_width_px"]).all()
    assert (current["cy_px"] < current["image_height_px"]).all()
