# tests/fruit_phenotyping/_analyzer/test_analyzer_baase.py

import cv2, numpy as np, pytest
from traitly.fruit_phenotyping._analyzer.base import _BaseFruitAnalyzer

@pytest.fixture
def img_path(tmp_path):
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(img, (50, 50), 20, (0, 0, 255), -1)
    p = tmp_path / "a.jpg"
    cv2.imwrite(str(p), img)
    return p

def test_init_sets_paths(img_path):
    b = _BaseFruitAnalyzer(img_path)
    assert b.input_path == str(img_path)
    assert b._is_directory is False
    assert b.workspace.img is None

def test_load_image_populates_workspace(img_path):
    b = _BaseFruitAnalyzer(img_path)
    b.load_image(plot=False)
    ws = b.workspace
    assert ws.img.shape == (100, 100, 3)
    assert ws.img_shape == (100, 100)
    assert ws.img_hsv.shape == ws.img.shape
    assert ws.img_name == "a.jpg"

def test_remove_roi_blanks_label_region(img_path):
    b = _BaseFruitAnalyzer(img_path)
    b.load_image(plot=False)
    b.workspace.label_roi = [{"x": 30, "y": 30, "width": 40, "height": 40}]
    b.generate_fruit_mask(plot=False, remove_roi=True)
    assert b.workspace.mask_fruit[40:60, 40:60].sum() == 0

def test_detect_fruits_stores_dilation_even_without_plot(img_path, monkeypatch):
    import traitly.fruit_phenotyping._analyzer.base as base_mod
    monkeypatch.setattr(base_mod, "find_fruits", lambda *a, **k: ([], {}))
    b = _BaseFruitAnalyzer(img_path)
    b.load_image(plot=False)
    b.generate_fruit_mask(plot=False)
    b.detect_fruits(plot=False, verbose=False, dilation_factor=2.5)
    assert b.workspace.dilation_factor == 2.5
