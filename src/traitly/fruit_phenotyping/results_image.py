# traitly/fruit_phenotyping/results_image.py
"""
Results container and output utilities for fruit phenotyping pipelines.

Provides :class:`ResultsImage`, which stores the annotated image and
morphology and color result tables produced by
:class:`~traitly.fruit_phenotyping.internal_analysis.FruitInternalAnalyzer`,
and exposes methods to save them to disk.
"""

# ============================================================================
# STANDARD LIBRARY
# ===========================================================================
import os
from typing import Any, Dict, Optional

# ============================================================================
# THIRD-PARTY LIBRARIES
# ============================================================================
import numpy as np
import pandas as pd

from traitly.utils.save_results import (
    _save_df,
    _save_img,
    _save_results,
    _resolve_output,
    _to_df,
)

class ResultsImage:
    """
    Container for annotated images and analysis results.

    Stores the RGB-converted annotated image alongside morphology and
    color result tables, and provides methods to save them to disk.
    Created and populated by
    :func:`~traitly.fruit_phenotyping.analysis.analyze_fruits_morphology`
    and :meth:`~traitly.fruit_phenotyping.internal_analysis.FruitInternalAnalyzer.analyze_color`.

    Parameters
    ----------
    res_img : np.ndarray
        Annotated image in BGR format. Converted to RGB internally for
        display compatibility.
    morphology_results : list, optional
        List of per-fruit morphology result dictionaries. Default is an
        empty list.
    color_results : list, optional
        List of per-fruit color result dictionaries. Default is an empty
        list.
    path : str or None, optional
        Filesystem path to the original source image, used to derive
        default output paths in save methods. Default is ``None``.
    processing_metadata : dict or None, optional
        Arbitrary metadata dictionary stored for reporting purposes.
        Default is ``None``.
    """

    def __init__(
        self,
        res_img: Optional[np.ndarray],
        morphology_results: list = None,
        color_results: list = None,
        path: Optional[str] = None,
        processing_metadata: Optional[Dict[str, Any]] = None,
    ):
        self.morphology_image = res_img
        self.color_image = None
        self.morphology_results = morphology_results if morphology_results is not None else []
        self.color_results = color_results if color_results is not None else []
        self.path = path

    def _resolve_img_to_save(
        self,
        image_type: str = 'auto',
    ) -> np.ndarray:
        """Return the requested annotated image, prioritizing morphology."""
        if image_type == 'morphology':
            img = self.morphology_image
        elif image_type == 'color':
            img = self.color_image
        elif image_type == 'auto':
            # Prefer morphology whenever available
            img = self.morphology_image if self.morphology_image is not None else self.color_image
        else:
            raise ValueError("image_type must be 'morphology', 'color', or 'auto'")

        if img is None:
            raise RuntimeError("No image available to save for the requested image_type.")

        return img

    def save_csv(
        self,
        output_path: Optional[str] = None,
        base_name: Optional[str] = None,
        sep: str = ",",
        data: str = "auto",
        verbose: bool = True,
    ) -> None:
        """
        Save morphology and/or color results to CSV files.

        Files are named ``<base_name>_morphology_results.csv`` and
        ``<base_name>_color_results.csv``.

        Parameters
        ----------
        output_path : str or None, optional
            Directory where files are saved. If None, the directory of
            :attr:`path` is used.
        base_name : str or None, optional
            File name stem. If None, derived from :attr:`path`.
        sep : str, optional
            Column separator. Default is ``','``.
        data : str, optional
            ``'auto'`` / ``'both'`` (save whatever is available, raise if
            nothing), ``'morphology'`` or ``'color'`` (that table is required).
        verbose : bool, optional
            If True, print each saved file path. Default is True.

        Raises
        ------
        ValueError
            If ``data`` is invalid, the requested table is empty, or no
            output location can be resolved.
        """
        mode = (data or "auto").strip().lower()
        if mode not in ("auto", "both", "morphology", "color"):
            raise ValueError("data must be one of: 'auto', 'morphology', 'color', 'both'.")

        out_dir, stem = _resolve_output(self.path, base_name, output_path)
        base_path = os.path.join(out_dir, stem)

        morph_df = _to_df(self.morphology_results)
        color_df = _to_df(self.color_results)

        if mode == "morphology":
            _save_results(morph_df, pd.DataFrame(), base_path, sep, verbose, require_morph=True)
        elif mode == "color":
            _save_results(pd.DataFrame(), color_df, base_path, sep, verbose, require_color=True)
        else:
            _save_results(morph_df, color_df, base_path, sep, verbose)

    def save_img(
        self,
        output_path: Optional[str] = None,
        base_name: Optional[str] = None,
        format: str = "jpg",
        quality: int = 95,
        image_type: str = "auto",
        verbose: bool = True,
    ) -> None:
        """Save the annotated image as ``<base_name>_processed.<format>``."""
        img_to_save = self._resolve_img_to_save(image_type=image_type)
        out_dir, stem = _resolve_output(self.path, base_name, output_path)
        _save_img(
            img_to_save,
            path=self.path,
            output_path=out_dir,
            base_name=f"{stem}_processed",
            format=format,
            verbose=verbose,
            quality=quality,
        )

    def save_all(
        self,
        output_path: Optional[str] = None,
        base_name: Optional[str] = None,
        format: str = "jpg",
        quality: int = 95,
        image_type: str = "auto",
        sep: str = ",",
        verbose: bool = True,
    ) -> None:
        """Save the annotated image and every non-empty results table."""
        img_to_save = self._resolve_img_to_save(image_type=image_type)
        out_dir, stem = _resolve_output(self.path, base_name, output_path)

        _save_img(
            img_to_save,
            path=self.path,
            output_path=out_dir,
            base_name=f"{stem}_processed",
            format=format,
            verbose=verbose,
            quality=quality,
        )
        _save_df(_to_df(self.morphology_results),
                    os.path.join(out_dir, f"{stem}_morphology_results.csv"),
                    "Morphology", sep=sep, verbose=verbose)

        _save_df(_to_df(self.color_results),
                    os.path.join(out_dir, f"{stem}_color_results.csv"),
                    "Color", sep=sep, verbose=verbose)
