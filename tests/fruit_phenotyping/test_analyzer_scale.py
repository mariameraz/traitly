# tests/fruit_phenotyping/_analyzer/test_analyzer_scale.py

import numpy as np, pytest
from traitly.fruit_phenotyping._analyzer.scale import calibrate_scale

IMG = np.zeros((70, 50, 3), dtype=np.uint8)

def test_only_width_cm_raises():
    with pytest.raises(ValueError):
        calibrate_scale(IMG, width_cm=5, verbose=False)

def test_width_and_length_fast_mode():
    s = calibrate_scale(IMG, width_cm=5, length_cm=7, verbose=False)
    assert s.px_per_cm is not None
    assert s.ref_roi is None

def test_skip_yolo_returns_pixels():
    s = calibrate_scale(IMG, skip_yolo=True, verbose=False)
    assert s.px_per_cm is None
