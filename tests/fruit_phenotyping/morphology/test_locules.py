import cv2
import numpy as np
import pytest

from traitly.fruit_phenotyping.morphology.locules import precalculate_locules_data
from traitly.fruit_phenotyping.morphology.structures import LoculeData

## create fake contours for the tests
def _rect_contour(x, y, w, h):
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cnts[0]

@pytest.fixture
def locule_contour():
    return np.array([[2, 2], [6, 2], [6, 6], [2, 6]], dtype=np.int32).reshape(-1, 1, 2)

def test_precalculate_locules_geometry(locule_contour):
    result = precalculate_locules_data(
        contours=[locule_contour],
        locules=[0],
        fruit_centroid=(0.0, 4.0))

    assert len(result) == 1

    locule = result[0]

    assert isinstance(locule, LoculeData)
    assert locule.contour_id == 0
    assert locule.centroid == (4.0, 4.0)
    assert locule.area == 16.0
    assert locule.perimeter == 16.0
    assert locule.polar_coord == (0.0, 4.0)
    assert locule.circularity == pytest.approx(np.pi / 4)


def test_precalculate_locules_reuses_contour(locule_contour):

    result = precalculate_locules_data(
        contours=[locule_contour],
        locules=[0],
        fruit_centroid=(0.0, 4.0))

    assert result[0].contour is locule_contour


def test_precalculate_locules_with_mask(locule_contour):
    mask = np.full((10, 10), 255, dtype=np.uint8)
    cv2.drawContours(mask, [locule_contour], -1, 0, cv2.FILLED)

    result = precalculate_locules_data(
        contours=[locule_contour],
        locules=[0],
        fruit_centroid=(0.0, 4.0),
        mask=mask)

    locule = result[0]

    assert locule.area == 25
    assert locule.circularity == pytest.approx(np.pi / 4)

def test_precalculate_locules_zero_area():
    contour = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int32).reshape(-1, 1, 2)
    result = precalculate_locules_data(
        contours=[contour],
        locules=[0],
        fruit_centroid=(0.0, 0.0))

    assert result == []

def test_precalculate_locules_empty():
    result = precalculate_locules_data(
        contours=[],
        locules=[],
        fruit_centroid=(0.0, 0.0))

    assert result == []

def test_precalculate_locules_data_valid():
    fruit = _rect_contour(0, 0, 100, 100)
    locule = _rect_contour(40, 40, 10, 10)

    data = precalculate_locules_data(
        [fruit, locule], [1], (50, 50))

    assert len(data) == 1
    assert isinstance(data[0], LoculeData)
    assert data[0].contour_id == 1
    assert 0 <= data[0].circularity <= 1



def test_precalculate_locules_data_skips_zero_area():
    degenerate = np.array([[[0, 0]], [[0, 0]], [[0, 0]]], dtype=np.int32)
    data = precalculate_locules_data([degenerate], [0], (0, 0))
    assert data == []
