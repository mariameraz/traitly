from pathlib import Path

import pandas as pd
import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from traitly.fruit_phenotyping import FruitInternalAnalyzer, FruitExternalAnalyzer

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent.parent / "data"

CASES = [
    "internal",
    "internal_dilation",
    "external",
    "internal_histogram"
]


def generate_color_results(case):
    if case == "external":
        analyzer = FruitExternalAnalyzer(DATA_DIR / "external" / "blue_bg" / "cranberry_blue_bg.jpg")
        analyzer.load_image(plot=False)
        analyzer.find_label(detect_text=True, verbose=False)
        analyzer.calibration(verbose=False)
        analyzer.generate_fruit_mask(plot=False)
        analyzer.detect_fruits(verbose=False)
    else:
        analyzer = FruitInternalAnalyzer(DATA_DIR / "internal" / "img_test_1.jpg")
        analyzer.load_image(plot=False)
        analyzer.find_label(detect_text=True, verbose=False)
        analyzer.calibration(verbose=False)
        analyzer.generate_fruit_mask(plot=False)
        analyzer.detect_fruits(verbose=False)

    result = analyzer.analyze_color(color_space="all", plot=False,display_table=True,
        get_color_histogram=case == "internal_histogram",
        **({"dilation_factor": 0.4} if case == "internal_dilation" else {}))

    assert not result.empty

    return result


@pytest.mark.parametrize("case", CASES)
def test_color_results(case, tmp_path):
    result = generate_color_results(case)
    current_path = tmp_path / f"{case}_color_results.csv"
    result.to_csv(current_path, index=False)

    prefix = "old" if case == "external" else "reference_v2"

    baseline = pd.read_csv(BASE_DIR / f"{prefix}_{case}_color_results.csv")
    current = pd.read_csv(current_path)

    new_columns = {"image_width_px", "image_height_px"}

    # Verify the expected columns
    assert current.columns.is_unique
    assert set(current.columns) == set(baseline.columns) | new_columns

    current = current.loc[:, baseline.columns]

    # Separate floating-point and other columns
    float_cols = baseline.select_dtypes(include="floating").columns
    other_cols = baseline.columns.difference(float_cols, sort=False)

    # Exact comparison of non-floating-point values
    assert_frame_equal(baseline[other_cols], current[other_cols], check_exact=True)

    # Allow minor numerical differences across platforms
    assert_frame_equal(baseline[float_cols], current[float_cols], check_exact=False, rtol=1e-6, atol=1e-8)

def test_histogram_matches_color_mean():
    statistics = generate_color_results("internal")
    histograms = generate_color_results("internal_histogram")

    r_cols = [f"R_{i}" for i in range(256)]
    counts = histograms[r_cols].to_numpy()

    histograms["R_mean_hist"] = (counts @ np.arange(256) / counts.sum(axis=1))
    total = statistics[statistics["tissue"] == "total_pericarp"]
    comparison = total.merge(histograms, on=["image_name", "label", "fruit_id"], validate="one_to_one", how="outer", indicator=True)

    assert comparison["_merge"].eq("both").all()

    np.testing.assert_allclose(comparison["R_mean"], comparison["R_mean_hist"], rtol=0, atol=1e-4)
