import pytest
from traitly.fruit_phenotyping import FruitExternalAnalyzer, FruitInternalAnalyzer
from traitly.fruit_phenotyping._analyzer.base import _BaseFruitAnalyzer

def test_analyzer_independence():
    assert not issubclass(FruitExternalAnalyzer, FruitInternalAnalyzer)
    assert issubclass(FruitExternalAnalyzer, _BaseFruitAnalyzer)
    assert issubclass(FruitInternalAnalyzer, _BaseFruitAnalyzer)

@pytest.mark.parametrize("method", ["enhance_locule_contrast", "generate_locule_mask", "generate_l_channel_histogram"])
def test_external_does_not_expose_internal_methods(method):
    assert not hasattr(FruitExternalAnalyzer, method)
