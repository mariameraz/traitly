import pytest

from traitly.fruit_phenotyping.morphology.derived import calculate_derived_metrics

@pytest.mark.parametrize("unit", ["px", "cm"])
def test_calculate_derived_metrics(unit):
    suffix = f'{unit}2'

    fruit_metrics = {
        f'fruit_area_{suffix}': 100.0,
        f'fruit_box_length_{unit}': 12.0,
        f'fruit_box_width_{unit}': 10.0}

    pericarp_metrics = {f'internal_cavity_area_{suffix}': 40.0}

    locule_metrics = {f'locules_total_area_{suffix}': 15.0}

    result = calculate_derived_metrics(
        fruit_metrics, pericarp_metrics, locule_metrics, unit)

    assert result['fruit_compactness'] == pytest.approx(100 / 120)
    assert result[f'outer_pericarp_area_{suffix}'] == pytest.approx(60)
    assert result[f'internal_flesh_area_{suffix}'] == pytest.approx(25)
    assert result['outer_pericarp_to_fruit_ratio'] == pytest.approx(0.6)
    assert result['internal_flesh_to_fruit_ratio'] == pytest.approx(0.25)
    assert result['locules_to_fruit_ratio'] == pytest.approx(0.15)
    assert result['locules_to_cavity_ratio'] == pytest.approx(0.375)
