from pathlib import Path
from itertools import combinations

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from traitly.fruit_phenotyping import FruitInternalAnalyzer

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent.parent / "data"

@pytest.mark.parametrize("contour_mode", ["raw", "hull", "approx", "ellipse", "circle"])

def test_internal_contour_modes(contour_mode, tmp_path):

    # Generate current results
    cran = FruitInternalAnalyzer(DATA_DIR / "internal" / "img_test_1.jpg")
    cran.load_image(plot=False)
    cran.find_label(detect_text=True, verbose=False)
    cran.calibration(verbose=False)
    cran.generate_fruit_mask(plot=False)
    cran.detect_fruits(verbose=False)
    cran.analyze_morphology(display_table=False, plot=False, contour_mode=contour_mode)

    cran.results.save_csv(output_path=tmp_path, base_name=contour_mode, verbose=False)

    # Load baseline (created with dev-0.4.0) and current results (refactoring process)
    baseline = pd.read_csv(BASE_DIR / f"old_{contour_mode}_morphology_results.csv")

    current = pd.read_csv(tmp_path / f"{contour_mode}_morphology_results.csv")

    # Verify exact equality
    assert_frame_equal(baseline, current, check_exact=True)


CONTOUR_MODES = ["raw", "hull", "approx", "ellipse", "circle"]

INVARIANT_TRAITS = [
    "fruit_solidity",
    "fruit_convexity",
]

TRANSFORMED_TRAITS = [
    "fruit_area_cm2",
    "fruit_perimeter_cm",
    "fruit_circularity",
    "fruit_major_axis_cm",
    "fruit_minor_axis_cm",
    "fruit_box_length_cm",
    "fruit_box_width_cm",
    "fruit_aspect_ratio"]

@pytest.fixture(scope="module")
def contour_results(tmp_path_factory):

    output_dir = tmp_path_factory.mktemp("contour_results")
    results = {}

    for mode in CONTOUR_MODES:

        cran = FruitInternalAnalyzer(DATA_DIR / "internal" / "img_test_1.jpg")

        cran.load_image(plot=False)
        cran.find_label(detect_text=True, verbose=False)
        cran.calibration(verbose=False)
        cran.generate_fruit_mask(plot=False)
        cran.detect_fruits(verbose=False)

        cran.analyze_morphology(
            display_table=False,
            plot=False,
            contour_mode=mode)

        cran.results.save_csv(
            output_path=output_dir,
            base_name=mode,
            verbose=False)

        results[mode] = pd.read_csv(output_dir / f"{mode}_morphology_results.csv")

    return results

@pytest.mark.parametrize("contour_mode", CONTOUR_MODES)
def test_internal_contour_modes(contour_mode, contour_results):

    baseline = pd.read_csv(BASE_DIR / f"old_{contour_mode}_morphology_results.csv")
    current = contour_results[contour_mode]
    assert_frame_equal(baseline, current, check_exact=True)


@pytest.mark.parametrize("contour_mode", CONTOUR_MODES[1:])
def test_invariant_traits(contour_mode, contour_results):

    baseline = contour_results["raw"].set_index("fruit_id")
    current = contour_results[contour_mode].set_index("fruit_id")

    assert_frame_equal(
        baseline[INVARIANT_TRAITS],
        current[INVARIANT_TRAITS],
        check_exact=True)

@pytest.mark.parametrize("mode_a, mode_b", list(combinations(CONTOUR_MODES, 2)))
def test_transformed_traits_differ(
    mode_a,
    mode_b,
    contour_results
):

    result_a = contour_results[mode_a].set_index("fruit_id")
    result_b = contour_results[mode_b].set_index("fruit_id")

    assert not result_a[TRANSFORMED_TRAITS].equals(
        result_b[TRANSFORMED_TRAITS]), f"Identical transformed traits for {mode_a} and {mode_b}"


@pytest.fixture(scope="module")
def dilation_results(tmp_path_factory):
    """Generate morphology results using the mask dilation method."""

    output_dir = tmp_path_factory.mktemp("dilation_results")

    cran = FruitInternalAnalyzer(DATA_DIR / "internal" / "img_test_1.jpg")
    cran.load_image(plot=False)
    cran.find_label(detect_text=True, verbose=False)
    cran.calibration(verbose=False)
    cran.generate_fruit_mask(plot=False)
    cran.detect_fruits(verbose=False)

    cran.analyze_morphology(display_table=False, plot=False, contour_mode="raw", dilation_factor=0.4)

    cran.results.save_csv(output_path=output_dir, base_name="dilation", verbose=False)

    return pd.read_csv(output_dir / "dilation_morphology_results.csv")

def test_internal_dilation_results(dilation_results):
    baseline = pd.read_csv(BASE_DIR / "old_dilation_morphology_results.csv")

    assert_frame_equal(baseline, dilation_results, check_exact=True)

def test_dilation_preserves_external_traits(contour_results, dilation_results):
    baseline = contour_results["raw"].set_index("fruit_id")
    current = dilation_results.set_index("fruit_id")

    # External traits should remain unchanged when only
    # the internal contour generation method is modified.
    external_traits = INVARIANT_TRAITS + TRANSFORMED_TRAITS

    assert_frame_equal(baseline[external_traits], current[external_traits], check_exact=True)


def test_dilation_preserves_locule_area(
    contour_results,
    dilation_results):
    baseline = contour_results["raw"].set_index("fruit_id")
    current = dilation_results.set_index("fruit_id")

    locule_traits = [
        "locules_total_area_cm2",
        "locules_mean_area_cm2",
        "locules_std_area_cm2",
        "locules_cv_area",
        "locules_mean_circularity",
        "locules_std_circularity",
        "locules_cv_circularity"]

    assert_frame_equal(baseline[locule_traits], current[locule_traits], check_exact=True)

def test_dilation_changes_internal_cavity_area(
    contour_results,
    dilation_results):
    baseline = contour_results["raw"].set_index("fruit_id")
    current = dilation_results.set_index("fruit_id")

    # Both methods should produce different internal cavity
    # areas for at least one fruit in this reference image.
    assert not baseline["internal_cavity_area_cm2"].equals(
        current["internal_cavity_area_cm2"])
