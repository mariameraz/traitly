import numpy as np

from traitly.fruit_phenotyping.visualization.annotations import (
    draw_internal_pericarp)


def test_draw_internal_pericarp():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    contour = np.array([(20, 20), (80, 20), (80, 80), (20, 80)], dtype=np.int32).reshape(-1, 1, 2)

    original_contour = contour.copy()
    color = (0, 240, 240)

    draw_internal_pericarp(
        img=img,
        inner_contour=contour,
        contour_color=color,
        contour_thickness=1)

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
