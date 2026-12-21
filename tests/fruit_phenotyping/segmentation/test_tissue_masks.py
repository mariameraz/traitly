import pytest

import cv2

from traitly.fruit_phenotyping.segmentation.tissue_mask import build_fruit_tissue_masks, TISSUES
from traitly.fruit_phenotyping.color_analysis import analyze_all_fruits_color
from traitly.fruit_phenotyping.morphology.config import FruitConfig
from traitly.fruit_phenotyping.visualization import annotations

import numpy as np
import pytest


def rectangle(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.int32).reshape(-1, 1, 2)


@pytest.fixture
def synthetic_fruit():
    mask = np.zeros((20, 20), dtype=np.uint8)
    # Fruit: 100 pixels
    mask[3:13, 3:13] = 255
    # Two locules: 4 pixels each
    mask[6:8, 6:8] = 0
    mask[9:11, 9:11] = 0
    # Neighboring fruit
    mask[3:6, 14:16] = 255
    contours = [rectangle(3, 3, 12, 12), rectangle(5, 5, 8, 8), rectangle(8, 8, 11, 11)]

    return mask, contours

@pytest.mark.parametrize("tissue", TISSUES)
def test_individual_tissue_matches_all_tissues(synthetic_fruit, tissue):
    mask, contours = synthetic_fruit
    all_tissues = build_fruit_tissue_masks(mask, contours, 0, [1, 2])
    individual = build_fruit_tissue_masks(mask, contours, 0, [1, 2], tissues=(tissue))

    assert set(individual.masks) == {tissue}

    np.testing.assert_array_equal(individual.masks[tissue], all_tissues.masks[tissue])



def test_annotation_reuses_inner_contour(synthetic_fruit, monkeypatch):
    mask, contours = synthetic_fruit
    fruit_map = {0: [1, 2]}

    img = np.full((*mask.shape, 3), 100, dtype=np.uint8)
    config = FruitConfig(label_position="none")

    inner_contours = {}

    analyze_all_fruits_color(
        img=img,
        mask=mask,
        contours=contours,
        fruit_locule_map=fruit_map,
        inner_contours=inner_contours)

    assert 0 in inner_contours
    assert inner_contours[0] is not None

    expected = img.copy()

    annotations.annotate_all_fruits(
        fruit_locule_map=fruit_map,
        contours=contours,
        annotated_img=expected,
        config=config)

    def unexpected_call(*args, **kwargs):
        pytest.fail("Internal cavity contour was recalculated")

    monkeypatch.setattr(
        annotations,
        "get_internal_pericarp_contour",
        unexpected_call)

    actual = img.copy()

    annotations.annotate_all_fruits(
        fruit_locule_map=fruit_map,
        contours=contours,
        annotated_img=actual,
        config=config,
        inner_contours=inner_contours)

    np.testing.assert_array_equal(expected, actual)
