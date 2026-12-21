# traitly/fruit_phenotyping/morphology/derived.py

"""Derived morphological traits calculated from primary measurements."""

# Standard
from typing import Dict

# Third party
import numpy as np

def calculate_derived_metrics(
    fruit_metrics: Dict[str, float],
    pericarp_metrics: Dict[str, float],
    locule_metrics: Dict[str, float],
    unit: str,
) -> Dict[str, float]:
    """
    Calculate derived area ratios and compactness from primary metrics.

    All inputs must share the same measurement unit ('cm' or 'px').
    Existing measurements are reused without recalculating contours,
    masks or geometric properties.
    """
    unit_suffix = 'cm2' if unit == 'cm' else 'px2'

    # Reuse fruit, pericarp and locule metrics
    fruit_area = fruit_metrics.get(f'fruit_area_{unit_suffix}', 0)
    inner_area = pericarp_metrics.get(f'internal_cavity_area_{unit_suffix}', 0)
    box_len = fruit_metrics.get(f'fruit_box_length_{unit}', 0)
    box_wid = fruit_metrics.get(f'fruit_box_width_{unit}', 0)
    locules_total_area = locule_metrics.get(f'locules_total_area_{unit_suffix}', np.nan)

    # Calculate derived metrics
    compactness = fruit_area / (box_len * box_wid) if (box_len > 0 and box_wid > 0) else np.nan
    outer_pericarp_area = fruit_area - inner_area
    internal_pericarp_area = inner_area - locules_total_area

    return {
        'fruit_compactness': compactness,

        # Absolute metrics
        f'outer_pericarp_area_{unit_suffix}': outer_pericarp_area,
        f'internal_flesh_area_{unit_suffix}': internal_pericarp_area,

        # Ratios and percentages
        'outer_pericarp_to_fruit_ratio': outer_pericarp_area / fruit_area if fruit_area > 0 else np.nan,
        'internal_flesh_to_fruit_ratio': internal_pericarp_area / fruit_area if fruit_area > 0 else np.nan,
        'locules_to_fruit_ratio': locules_total_area / fruit_area if fruit_area > 0 else np.nan,
        'locules_to_cavity_ratio': locules_total_area / inner_area if inner_area > 0 else np.nan
    }
