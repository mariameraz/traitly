# tests/fruit_phenotyping/internal/test_dilation_internal_mask.py

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from traitly.fruit_phenotyping import FruitInternalAnalyzer

valid_img = Path(__file__).parent.parent.parent / "data" / "internal" / "img_test_1.jpg"

DILATION_FACTOR = 0.04

# Traits expected to be different between hull and dilation internal contour segmentation:
CHANGING_COLS = [
    "internal_flesh_area_cm2",
    "outer_pericarp_area_cm2",
    "outer_pericarp_mean_thickness_cm",
    "outer_pericarp_cv_thickness",
    "outer_pericarp_std_thickness_cm",
    "outer_pericarp_to_fruit_ratio",
    "internal_flesh_to_fruit_ratio",
    "locules_to_cavity_ratio",
    "internal_cavity_area_cm2"
]

def _prepare(dilation_factor=None):
    c = FruitInternalAnalyzer(path=valid_img)
    c.load_image(plot=False)
    c.detect_label()
    c.calibration()
    c.generate_fruit_mask(plot=False)
    c.detect_fruits(plot=False, dilation_factor=dilation_factor)  # <- apply segmentation here
    return c

def _run_pipeline(dilation_factor=None):
    c = _prepare(dilation_factor)
    c.analyze_morphology(plot=False, display_table=False)
    return c

@pytest.fixture(scope="module")
def c_no_dilation():
    return _run_pipeline(None)

@pytest.fixture(scope="module")
def c_dilation_met():
    return _run_pipeline(DILATION_FACTOR)

@pytest.fixture(scope="module")
def c_dilation_in_analyze():
    c = _prepare()
    c.analyze_morphology(plot=False, display_table=False, dilation_factor=DILATION_FACTOR)
    return c

@pytest.fixture(scope="module")
def c_prepared():
    return _prepare()

def _check_area_sum(df):
    parts_sum = (
        df["outer_pericarp_area_cm2"]
        + df["internal_flesh_area_cm2"]
        + df["locules_total_area_cm2"].fillna(0)
    )
    diff = (parts_sum - df["fruit_area_cm2"]).abs()
    tolerance = np.maximum(0.05, 0.01 * df["fruit_area_cm2"])
    bad = df[diff > tolerance]
    assert bad.empty, (
        f"{len(bad)} fruit(s) where the sum of areas differs from fruit_area_cm2:\n"
        + pd.DataFrame({
            "fruit_area_cm2": df["fruit_area_cm2"],
            "parts_sum": parts_sum,
            "diff": diff,
        }).loc[bad.index].to_string()
    )

def test_area_sum_no_dilation(c_no_dilation):
    "The sum of internal areas should be equivalent to the fruit area"
    _check_area_sum(c_no_dilation.results.morphology_results)

def test_area_sum_dilation_method(c_dilation_met):
    "The sum of internal areas should be equivalent to the fruit area"
    _check_area_sum(c_dilation_met.results.morphology_results)


def test_dilation_changes_metrics(c_no_dilation, c_dilation_met):
    "When a dilation factor is applied, some traits are expected to be different"
    a = c_no_dilation.results.morphology_results.reset_index(drop=True)
    b = c_dilation_met.results.morphology_results.reset_index(drop=True)
    unchanged = [c for c in CHANGING_COLS if np.allclose(a[c], b[c], equal_nan=True)]
    assert not unchanged, f"Metrics identical with and without dilation: {unchanged}"

def test_other_metrics_identical(c_no_dilation, c_dilation_met):
    "Traits that doesn't depend in the internal contour shape should be identical regardless the method used"
    a = c_no_dilation.results.morphology_results.reset_index(drop=True)
    b = c_dilation_met.results.morphology_results.reset_index(drop=True)

    numeric_cols = a.select_dtypes(include="number").columns
    other_cols = [c for c in numeric_cols if c not in CHANGING_COLS]

    different = [
        c for c in other_cols
        if not np.allclose(a[c], b[c], equal_nan=True)
    ]
    assert not different, f"Metrics that changed with dilation: {different}"

def test_dilation_factor_in_analyze_morphology_equals_detect_fruits(c_dilation_met, c_dilation_in_analyze):
    "If dilation factor is passed in analyze_morphology instead of detect_fruits, results are the same."
    a = c_dilation_met.results.morphology_results.reset_index(drop=True)
    b = c_dilation_in_analyze.results.morphology_results.reset_index(drop=True)

    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-6)


@pytest.mark.parametrize("bad_value", [-0.4, 0, -10])
def test_dilation_factor_must_be_positive(c_prepared, bad_value):
    with pytest.raises(ValueError, match="dilation_factor"):
        c_prepared.analyze_morphology(plot=False, display_table=False, dilation_factor=bad_value)
