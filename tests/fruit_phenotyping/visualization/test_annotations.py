import pytest
import cv2
import numpy as np

from traitly.fruit_phenotyping.morphology.config import FruitConfig

from traitly.fruit_phenotyping.visualization.annotations import (
    draw_internal_pericarp, draw_fruit_label, annotate_all_fruits)


def test_draw_internal_pericarp():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    contour = np.array([(20, 20), (80, 20), (80, 80), (20, 80)], dtype=np.int32).reshape(-1, 1, 2)

    original_contour = contour.copy()
    color = (0, 240, 240)

    draw_internal_pericarp(img=img, inner_contour=contour, contour_color=color, contour_thickness=1)

    # The contour boundary should be drawn
    np.testing.assert_array_equal(img[20, 50], color)
    # The enclosed region should not be filled
    np.testing.assert_array_equal(img[50, 50], [0, 0, 0])
    # The input contour should remain unchanged
    np.testing.assert_array_equal(contour, original_contour)


def test_draw_empty_internal_pericarp():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    original = img.copy()

    draw_internal_pericarp(img=img, inner_contour=np.array([]))

    np.testing.assert_array_equal(img, original)

@pytest.fixture
def label_fruit_contour():
    return np.array([[150, 150], [250, 150], [250, 250], [150, 250]], dtype=np.int32, ).reshape(-1, 1, 2)


@pytest.mark.parametrize("position", ["top", "bottom", "left", "right"])
def test_draw_fruit_label_positions(label_fruit_contour,position):
    img = np.zeros((400, 400, 3), dtype=np.uint8)

    config = FruitConfig(label_position=position, font_scale=0.5, font_thickness=1)

    draw_fruit_label(img=img, fruit_contour=label_fruit_contour, sequential_id=1, config=config, n_locules=4)
    assert np.any(img != 0)


def test_draw_fruit_label_none(label_fruit_contour, monkeypatch):
    img = np.zeros((400, 400, 3), dtype=np.uint8)

    def unexpected_call(*args, **kwargs):
        pytest.fail("Label geometry should not be calculated")

    monkeypatch.setattr(cv2, "boundingRect", unexpected_call)
    draw_fruit_label(img=img, fruit_contour=label_fruit_contour, sequential_id=1, config=FruitConfig(label_position="none"))
    assert not np.any(img)

@pytest.mark.parametrize(
    "n_locules, expected_lines",
    [
        (0, ["id 1"]),
        (1, ["id 1: ", "1 loc"]),
        (4, ["id 1: ", "4 loc"]),
    ],
)
def test_draw_fruit_label_text(label_fruit_contour, n_locules, expected_lines,monkeypatch):
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    drawn_lines = []

    def track_text(img, text, *args, **kwargs):
        drawn_lines.append(text)
        return img

    monkeypatch.setattr(cv2, "putText", track_text)

    draw_fruit_label(img=img, fruit_contour=label_fruit_contour, sequential_id=1, config=FruitConfig(), n_locules=n_locules,)
    assert drawn_lines == expected_lines


def test_draw_fruit_label_preserves_contour(label_fruit_contour):
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    original_contour = label_fruit_contour.copy()

    draw_fruit_label(img=img, fruit_contour=label_fruit_contour, sequential_id=1, config=FruitConfig(), n_locules=4)
    np.testing.assert_array_equal(label_fruit_contour, original_contour)

def _rect_contour(x, y, w, h):
    return np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.int32).reshape(-1, 1, 2)

def test_annotate_all_fruits_without_labels():
     img = np.zeros((300, 300, 3), dtype=np.uint8)
     contours = [_rect_contour(20, 50, 60, 60), _rect_contour(150, 50, 60, 60)]
     config = FruitConfig(label_position='none')
     annotate_all_fruits(fruit_locule_map={0: [], 1: []}, contours=contours, annotated_img=img, config=config)

     assert img[40:120, 10:90].sum() > 0
     assert img[40:120, 140:220].sum() > 0

def test_annotate_external_fruits_skips_internal_contour(monkeypatch):
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    fruit = _rect_contour(50, 50, 80, 80)

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Internal contour should not be calculated")

    monkeypatch.setattr("traitly.fruit_phenotyping.visualization.annotations.get_internal_pericarp_contour",
        unexpected_call)

    annotate_all_fruits(fruit_locule_map={0: []}, contours=[fruit], annotated_img=img,config=FruitConfig())
    assert img.sum() > 0
