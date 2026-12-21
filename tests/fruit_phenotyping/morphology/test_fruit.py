import pytest
import numpy as np

from traitly.fruit_phenotyping.morphology.analysis import FruitConfig
from traitly.fruit_phenotyping.morphology.fruit import calculate_fruit_metrics
from traitly.fruit_phenotyping.morphology.structures import (
    FruitMetricsResult,
    AxisResult,
    BoundingBoxResult,
    FruitData
)


def test_calculate_fruit_metrics_px():
    contour = np.array([[0, 0], [8, 0], [8, 4], [0, 4]], dtype=np.int32).reshape(-1, 1, 2)

    fruit = FruitData(contour_id=0, original_contour=contour, centroid=(4.0, 2.0))

    result = calculate_fruit_metrics(
        fruit=fruit,
        px_per_cm=None,
        unit="px",
        config=FruitConfig(contour_mode="raw"))

    assert isinstance(result, FruitMetricsResult)
    assert isinstance(result.axes, AxisResult)
    assert isinstance(result.bounding_box, BoundingBoxResult)

    metrics = result.metrics

    assert metrics["cx"] == 4.0
    assert metrics["cy"] == 2.0

    assert metrics["fruit_box_length_px"] == pytest.approx(8.0)
    assert metrics["fruit_box_width_px"] == pytest.approx(4.0)
    assert metrics["fruit_aspect_ratio"] == pytest.approx(0.5)

    assert "fruit_box_length_cm" not in metrics

def test_calculate_fruit_metrics_cm():
    contour = np.array([[0, 0], [8, 0], [8, 4], [0, 4]], dtype=np.int32).reshape(-1, 1, 2)

    fruit = FruitData(contour_id=0, original_contour=contour, centroid=(4.0, 2.0))

    result = calculate_fruit_metrics(
        fruit=fruit,
        px_per_cm=2.0,
        unit="cm",
        config=FruitConfig(contour_mode="raw"))

    metrics = result.metrics

    assert metrics["fruit_box_length_cm"] == pytest.approx(4.0)
    assert metrics["fruit_box_width_cm"] == pytest.approx(2.0)
    assert metrics["fruit_aspect_ratio"] == pytest.approx(0.5)
    assert "fruit_box_length_px" not in metrics
