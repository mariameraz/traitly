import pytest
import cv2
import numpy as np

from traitly.fruit_phenotyping.morphology.config import FruitConfig

from traitly.fruit_phenotyping.visualization.annotations import (
    draw_internal_pericarp, draw_fruit_label)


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


def test_draw_fruit_label_blends_only_roi( label_fruit_contour, monkeypatch):
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    original_add_weighted = cv2.addWeighted
    blended_shapes = []

    def track_blending(src1, alpha, src2, beta, gamma, **kwargs):
        blended_shapes.append(src1.shape)

        # Both arrays should correspond to the same ROI
        assert src1.shape == src2.shape
        # The destination must share memory with the image
        assert np.shares_memory(kwargs["dst"], img)

        return original_add_weighted(src1, alpha, src2, beta, gamma, **kwargs)

    monkeypatch.setattr(cv2, "addWeighted", track_blending)

    draw_fruit_label(img=img, fruit_contour=label_fruit_contour, sequential_id=1,
        config=FruitConfig(label_opacity=0.5), n_locules=4)

    assert len(blended_shapes) == 1
    roi_shape = blended_shapes[0]

    assert roi_shape[0] < img.shape[0]
    assert roi_shape[1] < img.shape[1]


@pytest.mark.parametrize("opacity", [0.0, 1.0])
def test_draw_fruit_label_skips_unnecessary_blending(label_fruit_contour, opacity, monkeypatch):
    img = np.zeros((400, 400, 3), dtype=np.uint8)

    def unexpected_blending(*args, **kwargs):
        pytest.fail("Blending is unnecessary for this opacity")

    monkeypatch.setattr(cv2,"addWeighted", unexpected_blending)

    draw_fruit_label(img=img, fruit_contour=label_fruit_contour,
        sequential_id=1, config=FruitConfig(label_opacity=opacity), n_locules=4)

def test_draw_fruit_label_preserves_contour(label_fruit_contour):
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    original_contour = label_fruit_contour.copy()

    draw_fruit_label(img=img, fruit_contour=label_fruit_contour, sequential_id=1, config=FruitConfig(), n_locules=4)
    np.testing.assert_array_equal(label_fruit_contour, original_contour)
