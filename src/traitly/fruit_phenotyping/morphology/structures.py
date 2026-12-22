from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, List, Any

import numpy as np

@dataclass
class AxisResult:
    major_cm: float
    minor_cm: float
    major_px: float
    minor_px: float
    major_points: Optional[Tuple[np.ndarray, np.ndarray]] = None
    minor_points: Optional[Tuple[np.ndarray, np.ndarray]] = None

@dataclass
class BoundingBoxResult:
    length_cm: float
    width_cm: float
    length_px: float
    width_px: float
    points: np.ndarray

@dataclass
class FruitData:
    contour_id: int
    original_contour: np.ndarray
    centroid: Tuple[float, float]
    transformed_contour: Optional[np.ndarray] = None

    @property
    def contour(self) -> np.ndarray:
        """
        Return the transformed contour if available, otherwise return the original contour.
        """
        if self.transformed_contour is not None:
            return self.transformed_contour

        return self.original_contour


@dataclass
class FruitMetricsResult:
    metrics: Dict[str, float]
    axes: AxisResult
    bounding_box: BoundingBoxResult

@dataclass
class LoculeData:
    """Geometric properties of an individual locule."""
    contour_id: int
    centroid: Tuple[float, float]
    area: float
    perimeter: float
    contour: np.ndarray
    polar_coord: Tuple[float, float]
    circularity: float

@dataclass
class LoculeMetricsResult:
    """Processed locules and their morphological results."""

    data: List[LoculeData]
    metrics: Dict[str, float]
    symmetry_metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def filtered_ids(self) -> List[int]:
        """Return the original indices of filtered locules."""
        return [locule.contour_id for locule in self.data]

    @property
    def count(self) -> int:
        """Return the number of filtered locules."""
        return len(self.data)

@dataclass
class PericarpMetricsResult:
    """Morphological metrics and internal contour of a single fruit."""
    metrics: Dict[str, float]
    inner_contour: Optional[np.ndarray] = None

@dataclass
class FruitMorphologyResult:
    """Complete morphological results and geometry of a single fruit."""

    fruit: FruitData
    fruit_metrics: FruitMetricsResult

    locule_metrics: Optional[LoculeMetricsResult] = None
    pericarp_metrics: Optional[PericarpMetricsResult] = None
    derived_metrics: Dict[str, float] = field(default_factory=dict)

    def to_metrics_dict(self) -> Dict[str, float]:
        """Combine all available morphological metrics."""
        metrics = dict(self.fruit_metrics.metrics)

        if self.pericarp_metrics is not None:
            metrics.update(self.pericarp_metrics.metrics)

        if self.locule_metrics is not None:
            metrics.update(self.locule_metrics.metrics)
            metrics.update(self.locule_metrics.symmetry_metrics)

        metrics.update(self.derived_metrics)
        return metrics

    def to_record(self, sequential_id: int, unit: str,) -> Dict[str, Any]:
        """Create a flat record containing fruit identification and metrics."""
        cx, cy = self.fruit.centroid

        record = {
            'fruit_id': sequential_id,
            'unit': unit,
            'cx': cx,
            'cy': cy}

        if self.locule_metrics is not None:
            record['n_locules'] = self.locule_metrics.count

        record.update(self.to_metrics_dict())
        return record
