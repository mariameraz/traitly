import numpy as np

from traitly.fruit_phenotyping.morphology.geometry import compute_axes

def test_compute_axes_rectangle():
    contour = np.array(
        [[0, 0], [4, 0], [4, 3], [0, 3]], dtype=np.int32).reshape(-1, 1, 2)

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
