# tests/fruit_phenotyping/_analyzer/test_analyzer_helpers.py
#
import numpy as np
from traitly.fruit_phenotyping._analyzer.helpers import _fill_box, draw_detections


def test_fill_box_basic():
    m = np.zeros((20, 20), dtype=np.uint8)
    _fill_box(m, 5, 5, 4, 4)
    assert m[5:10, 5:10].all() # cv2.rectangle inclues the final border
    assert m.sum() == 255 * 25

def test_fill_box_expansion_grows_box():
    m = np.zeros((30, 30), dtype=np.uint8)
    _fill_box(m, 10, 10, 4, 4, expansion=2)
    assert m[8, 8] == 255 and m[16, 16] == 255

def test_fill_box_clamps_at_border_without_overextending():
    m = np.zeros((30, 30), dtype=np.uint8)
    _fill_box(m, 0, 0, 4, 4, expansion=5)
    # rigth border should be x = 4+5 = 9 and not 14
    assert m[0, 9] == 255
    assert m[0, 12] == 0

def test_draw_detections_does_not_modify_input():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    contours = [np.array([[[5, 5]], [[40, 5]], [[40, 40]], [[5, 40]]], dtype=np.int32)]
    out = draw_detections(img, contours, {0: []}, (50, 50))
    assert img.sum() == 0 # original
    assert out.sum() > 0 # something was added

def test_draw_detections_external_only_skips_locules():
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    contours = [np.array([[[5, 5]], [[40, 5]], [[40, 40]], [[5, 40]]], dtype=np.int32)]
    draw_detections(img, contours, {0: []}, (50, 50)) # it shouldn't give us error
