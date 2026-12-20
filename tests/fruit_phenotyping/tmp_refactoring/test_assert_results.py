from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal

BASE_DIR = Path(__file__).resolve().parent
new_res = Path(__file__).parent.parent.parent / "data" / "internal" / "img_test_1_morphology_results.csv"


def test_internal_results():
    baseline = pd.read_csv(BASE_DIR / "old_internal_res.csv")
    current = pd.read_csv(new_res)

    assert_frame_equal(baseline, current, check_exact=True)
