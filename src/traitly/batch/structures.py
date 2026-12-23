# traitly/batch/structures.py

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class ImageAnalysisResult:
    """General results produced by an image analyzer."""
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    annotated_image: Optional[np.ndarray] = None
    error: Optional[str] = None
    image_filename: Optional[str] = None
