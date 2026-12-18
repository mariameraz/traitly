# tests/fruit_phenotyping/internal/test_dilation_internal_mask.py

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


valid_img = Path(__file__).parent.parent.parent / "data" / "internal" / "img_test_1.jpg"

##

def test_all_traits_are_positive(cranberry_valid):
    "All numeric morphology traits must be >= 0 (NaN allowed, for example, fruits with < 3 locules)"
    df = cranberry_valid.results.morphology_results
    numeric = df.select_dtypes(include="number") # its going to select label as well, but it should be positive too

    assert not numeric.empty, "No numeric columns found"

    negative = (numeric < 0)  # NaN < 0 is False, so NaN values are ignored
    bad_cols = negative.any()
    bad_cols = bad_cols[bad_cols].index.tolist()

    assert not bad_cols, (
        f"Negative values found in: {bad_cols}\n"
        + numeric.loc[negative.any(axis=1), bad_cols].to_string()
    )

def test_no_negative_measurements(cranberry_valid):
    """All pixel and cm measurements must be positive"""
    df = cranberry_valid.results.morphology_results

    measurement_cols = [col for col in df.columns
                        if col.endswith("_cm")
                        or col.endswith("_cm2")
                        or col.endswith("_px")
                        or col.endswith("_px2")]

    assert measurement_cols, "No measurement columns found"

    for col in measurement_cols:
        assert pd.api.types.is_numeric_dtype(df[col]), (
            f"Column '{col}' is not numeric (dtype={df[col].dtype}). "
            f"Sample values: {df[col].head().tolist()}")
        bad = df[df[col] < 0][col]
        assert bad.empty, (f"Column '{col}' has {len(bad)} negative value(s):\n{bad.to_string()}")

def test_axis_orientation(cranberry_valid):
    """Major axis/length should always be greater than minor axis/width"""
    df = cranberry_valid.results.morphology_results

    required_cols = [
        "fruit_major_axis_cm",
        "fruit_minor_axis_cm",
        "fruit_box_length_cm",
        "fruit_box_width_cm"
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"

    assert (df["fruit_major_axis_cm"] >= df["fruit_minor_axis_cm"]).all(), \
        "Found rows where major_axis < minor_axis"

    assert (df["fruit_box_length_cm"] >= df["fruit_box_width_cm"]).all(), \
        "Found rows where box_length < box_width"


def test_ratio_traits_in_range(cranberry_valid):
    """All traits ending in 'ratio' must be between 0 and 1"""
    df = cranberry_valid.results.morphology_results

    ratio_cols = [col for col in df.columns if col.endswith("ratio")]

    assert ratio_cols, "No ratio columns found"

    for col in ratio_cols:
        out_of_range = df[(df[col] < 0) | (df[col] > 1)][col]
        assert out_of_range.empty, (
            f"Column '{col}' has {len(out_of_range)} value(s) outside [0, 1]:\n"
            f"{out_of_range.to_string()}"
        )

def test_circularity_in_range(cranberry_valid):
    "All circularity measurements must be between 0 and 1"
    df = cranberry_valid.results.morphology_results

    excluded = {"locules_cv_circularity"}
    circ_cols = [col for col in df.columns if col.endswith("circularity") and col not in excluded]

    assert circ_cols, "No circularity columns found"

    for col in circ_cols:
        out_of_range = df[(df[col] < 0) | (df[col] > 1)][col]
        assert out_of_range.empty, (
            f"Column '{col}' has {len(out_of_range)} value(s) outside [0, 1]:\n"
            f"{out_of_range.to_string()}"
        )

def test_cv_in_range(cranberry_valid):
    "All coefficient of variation (%) columns must be between 0 and 100"
    df = cranberry_valid.results.morphology_results

    cv_cols = [col for col in df.columns if "_cv_" in col]

    assert cv_cols, "No CV columns found"

    for col in cv_cols:
        out_of_range = df[(df[col] < 0) | (df[col] > 100)][col]
        assert out_of_range.empty, (
            f"Column '{col}' has {len(out_of_range)} value(s) outside [0, 100]:\n"
            f"{out_of_range.to_string()}"
        )
