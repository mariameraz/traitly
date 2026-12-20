import numpy as np
import pytest

from traitly.fruit_phenotyping.morphology.geometry import compute_rotated_box, rotate_box, compute_axes

def test_compute_axes_rectangle():
    contour = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], dtype=np.int32).reshape(-1, 1, 2)
    axes = compute_axes(contour, px_per_cm=2)

    assert np.isclose(axes.major_px, 5.0)
    assert np.isclose(axes.major_cm, 2.5)

    assert axes.major_points is not None
    assert axes.minor_points is not None

    a, b = axes.major_points
    c, d = axes.minor_points

    assert np.isclose(np.linalg.norm(b - a), axes.major_px)
    assert np.isclose(np.linalg.norm(d - c), axes.minor_px)
    assert np.isclose(np.dot(b - a, d - c), 0)


def test_compute_rotated_box_rectangle():
    contour = np.array([[0, 0], [8, 0], [8, 4], [0, 4]], dtype=np.int32).reshape(-1, 1, 2)
    box = compute_rotated_box(contour, px_per_cm=2)

    assert np.isclose(box.length_px, 8.0)
    assert np.isclose(box.width_px, 4.0)
    assert np.isclose(box.length_cm, 4.0)
    assert np.isclose(box.width_cm, 2.0)
    assert box.points.shape == (4, 2)

def test_compute_rotated_box_without_calibration():
    contour = np.array([[0, 0], [8, 0], [8, 4], [0, 4]], dtype=np.int32).reshape(-1, 1, 2)
    box = compute_rotated_box(contour)

    assert np.isnan(box.length_cm)
    assert np.isnan(box.width_cm)
    assert np.isclose(box.length_px, 8.0)
    assert np.isclose(box.width_px, 4.0)

def test_rotate_box_requires_image():
    contour = np.array([[0, 0], [8, 0], [8, 4], [0, 4]], dtype=np.int32).reshape(-1, 1, 2)

    with pytest.raises(ValueError, match="img must be provided when draw_box=True"):
        rotate_box(contour, draw_box=True)
