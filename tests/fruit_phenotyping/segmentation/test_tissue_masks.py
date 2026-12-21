import pytest

from traitly.fruit_phenotyping.segmentation.tissue_mask import build_fruit_tissue_masks, TISSUES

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
