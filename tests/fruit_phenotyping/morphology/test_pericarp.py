import cv2
import numpy as np
import pytest

from traitly.fruit_phenotyping.morphology.pericarp import (
    calculate_pericarp_thickness_radial,
    calculate_internal_cavity_area,
    calculate_pericarp_metrics)
from traitly.fruit_phenotyping.morphology.config import FruitConfig
from traitly.fruit_phenotyping.morphology.structures import FruitData, PericarpMetricsResult
from traitly.fruit_phenotyping.segmentation.contours import get_internal_pericarp_contour

C = (150, 150)
SHAPE = (300, 300)

KEYS_PX = {"outer_pericarp_mean_thickness_px",
    "outer_pericarp_std_thickness_px",
    "outer_pericarp_cv_thickness",
    "fruit_lobedness_px"}


def _make_contour(points):
    """Create a contour in OpenCV format."""
    return np.array(points, dtype=np.int32).reshape(-1, 1, 2)


def _ellipse(center, axes, angle=0):
    """Generate an elliptical contour."""
    return cv2.ellipse2Poly(center, axes, angle, 0, 360, 1).reshape(-1, 1, 2)


def _circle(center, radius):
    """Generate a circular contour."""
    return _ellipse(center, (radius, radius))


def _rect_contour(x, y, w, h):
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cnts[0]

@pytest.fixture
def concentric_contours():
    """Generate concentric circular contours with known radii."""
    outer_contour = _circle((100, 100), 60)
    inner_contour = _circle((100, 100), 40)

    return outer_contour, inner_contour


@pytest.fixture
def square_outer_contour():
    """Generate a square outer contour centered at (50, 50)."""
    return _make_contour([(10, 10), (90, 10), (90, 90), (10, 90)])


def test_output_keys_and_types_in_pixels():
    res = calculate_pericarp_thickness_radial(_circle(C, 100), _circle(C, 60), C, SHAPE)
    assert set(res) == KEYS_PX
    assert all(isinstance(v, float) for v in res.values())


def test_pericarp_thickness_concentric_circles(concentric_contours):
    outer, inner = concentric_contours

    result = calculate_pericarp_thickness_radial(
        outer_contour=outer,
        inner_contour=inner,
        fruit_centroid=(100.0, 100.0),
        img_shape=(200, 200),
        num_rays=180,
        px_per_cm=None)

    assert result["outer_pericarp_mean_thickness_px"] == pytest.approx(20.0, abs=1.5)
    assert result["outer_pericarp_std_thickness_px"] < 2.0
    assert result["fruit_lobedness_px"] < 2.0


@pytest.mark.parametrize("num_rays", [36, 90, 180, 360])
def test_num_rays_does_not_change_result_much(num_rays):
    res = calculate_pericarp_thickness_radial(_circle(C, 100), _circle(C, 60), C, SHAPE,
        num_rays=num_rays)

    assert res["outer_pericarp_mean_thickness_px"] == pytest.approx(40, abs=3)


@pytest.mark.parametrize("angle", [30, 45, 90, 135])
def test_rotation_invariance(angle):
    c = (200, 200)

    base = calculate_pericarp_thickness_radial(_ellipse(c, (120, 70), 0), _ellipse(c, (80, 35), 0), c,
        (400, 400))

    rot = calculate_pericarp_thickness_radial(_ellipse(c, (120, 70), angle), _ellipse(c, (80, 35), angle),
        c, (400, 400))

    for k in ("outer_pericarp_mean_thickness_px", "fruit_lobedness_px"):
        assert rot[k] == pytest.approx(base[k], rel=0.05, abs=1.5)


def test_translation_invariance():
    c1, c2 = (150, 150), (350, 300)

    r1 = calculate_pericarp_thickness_radial(_ellipse(c1, (100, 70)), _ellipse(c1, (60, 30)), c1,
        (300, 300))

    r2 = calculate_pericarp_thickness_radial(_ellipse(c2, (100, 70)), _ellipse(c2, (60, 30)),
        c2, (600, 600))

    for k in r1:
        assert r2[k] == pytest.approx(r1[k], abs=1e-6)


def test_float_centroid_is_accepted():
    res = calculate_pericarp_thickness_radial(_circle(C, 100), _circle(C, 60), (150.4, 149.7),
        SHAPE)

    assert res["outer_pericarp_mean_thickness_px"] == pytest.approx(40, abs=4)

def test_cm_conversion_matches_px():
    args = (_circle(C, 100), _circle(C, 60), C, SHAPE)

    px = calculate_pericarp_thickness_radial(*args)
    cm = calculate_pericarp_thickness_radial(*args, px_per_cm=50.0)

    assert cm["outer_pericarp_mean_thickness_cm"] == pytest.approx(
        px["outer_pericarp_mean_thickness_px"] / 50)

    assert cm["outer_pericarp_std_thickness_cm"] == pytest.approx(
        px["outer_pericarp_std_thickness_px"] / 50)

    assert cm["fruit_lobedness_cm"] == pytest.approx(
        px["fruit_lobedness_px"] / 50)

    # CV should not have dimensions
    assert cm["outer_pericarp_cv_thickness"] == pytest.approx(
        px["outer_pericarp_cv_thickness"])


@pytest.mark.parametrize("bad", [None, 0, -3.0, "abc"])
def test_invalid_px_per_cm_falls_back_to_pixels(bad):
    res = calculate_pericarp_thickness_radial(_circle(C, 100), _circle(C, 60),
        C, SHAPE, px_per_cm=bad)

    assert set(res) == KEYS_PX

def test_pericarp_thickness_convex_inner_contour(square_outer_contour):
    inner_contour = _make_contour([(30, 30), (70, 30), (70, 70), (30, 70)])

    result = calculate_pericarp_thickness_radial(
        outer_contour=square_outer_contour,
        inner_contour=inner_contour,
        fruit_centroid=(50.0, 50.0),
        img_shape=(100, 100),
        num_rays=1)

    assert result["outer_pericarp_mean_thickness_px"] == 20.0


def test_pericarp_thickness_nonconvex_inner_contour(square_outer_contour):
    # Non-convex contour with multiple intersections
    # along the ray at angle zero
    inner_contour = _make_contour([(40, 40), (55, 40), (55, 60), (65, 60), (65, 40),
        (75, 40), (75, 70), (40, 70)])

    result = calculate_pericarp_thickness_radial(
        outer_contour=square_outer_contour,
        inner_contour=inner_contour,
        fruit_centroid=(50.0, 50.0),
        img_shape=(100, 100),
        num_rays=1)

    # The last intersection with the inner region is at x=75.
    # Thickness = (90 - 50) - (75 - 50) = 15 px.
    assert result["outer_pericarp_mean_thickness_px"] == 15.0


def test_pericarp_thickness_no_inner_intersection(square_outer_contour):
    # Inner contour outside the sampled ray
    inner_contour = _make_contour([(30, 20), (40, 20), (40, 30), (30, 30)])

    result = calculate_pericarp_thickness_radial(
        outer_contour=square_outer_contour,
        inner_contour=inner_contour,
        fruit_centroid=(50.0, 50.0),
        img_shape=(100, 100),
        num_rays=1)

    # No inner intersection: thickness equals the outer radius.
    assert result["outer_pericarp_mean_thickness_px"] == 40.0

def test_no_valid_rays_returns_nan():
    """Inner > outer, therefore no valid rays."""
    res = calculate_pericarp_thickness_radial(_circle(C, 60), _circle(C, 100),
        C, SHAPE)

    assert set(res) == KEYS_PX
    assert all(np.isnan(v) for v in res.values())


def test_pericarp_thickness_no_valid_thickness(square_outer_contour):
    # Identical inner and outer boundaries
    result = calculate_pericarp_thickness_radial(
        outer_contour=square_outer_contour,
        inner_contour=square_outer_contour.copy(),
        fruit_centroid=(50.0, 50.0),
        img_shape=(100, 100),
        num_rays=1)

    assert all(np.isnan(value) for value in result.values())


def test_fruit_touching_image_border_does_not_crash():
    c = (30, 30)

    res = calculate_pericarp_thickness_radial(_circle(c, 50), _circle(c, 20), c,(200, 200))

    assert np.isfinite(res["outer_pericarp_mean_thickness_px"])
    assert res["outer_pericarp_mean_thickness_px"] > 0


def test_inputs_are_not_modified():
    outer, inner = _circle(C, 100), _circle(C, 60)
    outer_copy, inner_copy = outer.copy(), inner.copy()
    calculate_pericarp_thickness_radial(outer, inner, C, SHAPE)

    np.testing.assert_array_equal(outer, outer_copy)
    np.testing.assert_array_equal(inner, inner_copy)

#################################################################################################
# Internal cavity area
#################################################################################################

def test_internal_cavity_pixel_area():
    inner_contour = _make_contour([(10, 10), (20, 10), (20, 20), (10, 20)])
    area_cm2, area_px2 = calculate_internal_cavity_area(inner_contour=inner_contour)

    # Pixel count includes the contour boundary: 11 x 11 pixels
    assert area_px2 == 121
    assert np.isnan(area_cm2)

def test_internal_cavity_area_conversion():
    inner_contour = _make_contour([(10, 10), (20, 10), (20, 20), (10, 20)])
    area_cm2, area_px2 = calculate_internal_cavity_area(inner_contour=inner_contour, px_per_cm=10.0)

    assert area_px2 == 121
    assert area_cm2 == pytest.approx(1.21)

def test_internal_cavity_empty_contour():
    area_cm2, area_px2 = calculate_internal_cavity_area(inner_contour=np.array([]))

    assert np.isnan(area_cm2)
    assert np.isnan(area_px2)

@pytest.mark.parametrize("bad", [None, 0, -3.0, "abc"])
def test_internal_cavity_invalid_calibration(bad, square_outer_contour
):
    area_cm2, area_px2 = calculate_internal_cavity_area(inner_contour=square_outer_contour,
        px_per_cm=bad)

    assert np.isnan(area_cm2)
    assert area_px2 == 81 * 81

def test_internal_cavity_area_preserves_contour(
    square_outer_contour):
    original = square_outer_contour.copy()
    calculate_internal_cavity_area(inner_contour=square_outer_contour)
    np.testing.assert_array_equal(square_outer_contour, original)

def test_internal_cavity_nonconvex_area():
    # Non-convex contour with a rectangular indentation
    inner_contour = _make_contour([(10, 10), (30, 10), (30, 20), (20, 20), (20, 30), (10, 30)])

    _, area_px2 = calculate_internal_cavity_area(inner_contour=inner_contour)

    # Full square minus the missing 10 x 10 pixel region
    assert area_px2 == (21 * 21) - (10 * 10)


@pytest.fixture
def fruit_with_locules():
    """Generate a fruit with four internal locules."""

    outer_contour = _circle((100, 100), 60)
    locule_contours = [
        _circle((85, 85), 10), _circle((115, 85), 10),
        _circle((85, 115), 10), _circle((115, 115), 10)]
    contours = [outer_contour, *locule_contours]
    fruit = FruitData(contour_id=0, original_contour=outer_contour, centroid=(100.0, 100.0))

    return fruit, contours, [1, 2, 3, 4]


@pytest.mark.parametrize("unit, px_per_cm", [("px", None), ("cm", 10.0)])
def test_calculate_pericarp_metrics_no_locules(
    fruit_with_locules,
    unit,
    px_per_cm,
):
    fruit, contours, _ = fruit_with_locules

    result = calculate_pericarp_metrics(
        filtered_locule_ids=[],
        contours=contours,
        fruit=fruit,
        img_shape=(200, 200),
        px_per_cm=px_per_cm,
        config=FruitConfig(),
        unit=unit)

    assert isinstance(result, PericarpMetricsResult)
    assert result.inner_contour.size == 0

    expected_keys = {
        f'internal_cavity_area_{unit}2',
        f'outer_pericarp_mean_thickness_{unit}',
        f'outer_pericarp_std_thickness_{unit}',
        'outer_pericarp_cv_thickness',
        f'fruit_lobedness_{unit}'}

    assert set(result.metrics) == expected_keys
    assert all(np.isnan(v) for v in result.metrics.values())

def test_pericarp_metrics_reuses_inner_contour(
    fruit_with_locules,
    monkeypatch,
):
    from traitly.fruit_phenotyping.morphology import pericarp

    fruit, contours, locule_ids = fruit_with_locules

    original_get_contour = pericarp.get_internal_pericarp_contour
    original_area = pericarp.calculate_internal_cavity_area
    original_thickness = pericarp.calculate_pericarp_thickness_radial

    generated_contours = []
    area_contours = []
    thickness_contours = []

    def track_contour(*args, **kwargs):
        contour = original_get_contour(*args, **kwargs)
        generated_contours.append(contour)
        return contour

    def track_area(inner_contour, **kwargs):
        area_contours.append(inner_contour)
        return original_area(inner_contour, **kwargs)

    def track_thickness(*args, **kwargs):
        thickness_contours.append(kwargs['inner_contour'])
        return original_thickness(*args, **kwargs)

    monkeypatch.setattr(pericarp, "get_internal_pericarp_contour", track_contour)
    monkeypatch.setattr(pericarp, "calculate_internal_cavity_area", track_area)
    monkeypatch.setattr(pericarp, "calculate_pericarp_thickness_radial", track_thickness)

    result = pericarp.calculate_pericarp_metrics(
        filtered_locule_ids=locule_ids,
        contours=contours,
        fruit=fruit,
        img_shape=(200, 200),
        px_per_cm=None,
        config=FruitConfig(),
        unit='px')

    # The internal contour should be generated only once
    assert len(generated_contours) == 1
    assert len(area_contours) == 1
    assert len(thickness_contours) == 1

    # All operations should use the same contour object
    assert area_contours[0] is generated_contours[0]
    assert thickness_contours[0] is generated_contours[0]
    assert result.inner_contour is generated_contours[0]

@pytest.mark.parametrize("bad", [0, -1, -0.5])
def test_internal_pericarp_contour_invalid_dilation(bad):
    with pytest.raises(ValueError, match="dilation_factor must be positive"):

        get_internal_pericarp_contour(locules=[],
            contours=[], dilation_factor=bad)
