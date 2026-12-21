from pathlib import Path

import pandas as pd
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

    baseline = pd.read_csv(BASE_DIR / f"old_{case}_color_results.csv")
    current = pd.read_csv(current_path)

    assert_frame_equal(baseline, current, check_exact=True)
