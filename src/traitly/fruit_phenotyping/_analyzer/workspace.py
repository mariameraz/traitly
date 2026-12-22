from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

@dataclass
class AnalysisWorkspace:
    img: Optional[np.ndarray] = None
    img_hsv: Optional[np.ndarray] = None
    img_shape: Optional[Tuple[int, int]] = None
    img_name: Optional[str] = None
    label_roi: Optional[list] = None
    ref_roi: Optional[list] = None
    checker_coords: Optional[dict] = None
    mask_fruit: Optional[np.ndarray] = None
    mask_locules: Optional[np.ndarray] = None
    contours: Optional[list] = None
    fruit_locule_map: Optional[dict] = None
    dilation_factor: Optional[float] = None
    l_transformed: Optional[np.ndarray] = None

    @property
    def active_mask(self):
        "If mask_locules is created, detect fruits over this mask instead of mask_fruit"
        return self.mask_locules if self.mask_locules is not None else self.mask_fruit
