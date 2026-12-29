"""
Traitly: Phenotyping analysis of fruits in images using computer vision.
"""
import re
from importlib.metadata import metadata, PackageNotFoundError

from .pdf import pdf_to_img
from .utils.basic_functions import load_img, plot_img
from .fruit_phenotyping import FruitInternalAnalyzer, FruitExternalAnalyzer
from .batch import BatchAnalyzer
from .color_correction import ColorCorrection

# Package metadata
try:
    _meta = metadata("traitly")
    __version__ = _meta["Version"]

    _raw = _meta.get("Author-email") or ""
    _entries = re.split(r",\s*(?=[^<>]*(?:<|$))", _raw)

    __authors__ = [
        re.match(r"^(.*?)\s*<", a).group(1).strip()
        for a in _entries if "<" in a]
    __author__ = ", ".join(__authors__)

except PackageNotFoundError:
    __version__ = "unknown"
    __authors__ = []
    __author__ = "unknown"

# Public API
__all__ = [
    "__version__",
    "__author__",
    "__authors__",
    "load_img",
    "plot_img",
    "pdf_to_img",
    "FruitInternalAnalyzer",
    "FruitExternalAnalyzer",
    "BatchAnalyzer",
    "ColorCorrection"]
