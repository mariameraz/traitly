from typing import List, Optional, Tuple

import numpy as np

from .config import FruitConfig
from .structures import FruitData
from ..segmentation.contours import get_fruit_contour


def prepare_fruit_data(
    fruit_id: int,
    contours: List[np.ndarray],
    fruit_centroids: List[Optional[Tuple[float, float]]],
    config: FruitConfig,
) -> Optional[FruitData]:
    """
    Prepare contour and centroid data for a single fruit.

    Returns None if the fruit centroid could not be calculated.
    """
    fruit_centroid = fruit_centroids[fruit_id]

    if fruit_centroid is None:
        return None

    fruit_contour = get_fruit_contour(
        fruit_id=fruit_id,
        contours=contours,
        contour_mode=config.contour_mode,
        epsilon=config.epsilon,
    )

    return FruitData(
        contour_id=fruit_id,
        contour=fruit_contour,
        centroid=fruit_centroid,
    )
