import os
from typing import Optional, Tuple

import cv2
import pandas as pd
import numpy as np

from traitly.utils.basic_functions import detect_img_name
from traitly.utils.constants import valid_extensions

def _ensure_dir_exists(path: str) -> str:
    """
    Ensure the parent directory of ``path`` exists and return its absolute path.

    Uses an internal cache (``_dir_cache``) to avoid redundant filesystem
    checks across repeated calls with the same directory.

    Parameters
    ----------
    path : str
        File path whose parent directory should be created if absent.
        Supports ``~`` expansion.

    Returns
    -------
    str
        Absolute version of ``path`` with its parent directory guaranteed
        to exist.
    """

    abs_path = os.path.abspath(os.path.expanduser(path))
    dir_path = os.path.dirname(abs_path)

    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path, exist_ok=True)

    return abs_path

def _save_df(
    df: pd.DataFrame,
    output_path: str,
    base_name: str,
    sep: str = ",",
    verbose: bool = True
) -> bool:
    """Save df if not empty. Returns True if saved."""

    if df is None or df.empty:
        return False

    if not output_path.lower().endswith(".csv"):
        output_path += ".csv"

    output_path = _ensure_dir_exists(output_path)
    df.to_csv(output_path, sep=sep, index=False, encoding="utf-8", na_rep="NaN")

    if verbose:
        print(f"– {base_name} CSV saved at: {output_path}")

    return True

def _save_img(img, path, output_path=None, format=None, verbose=True,
              quality=95, base_name=None):
    """
    Save an image to disk as ``{output_path}/{base_name}.{format}``.

    Parameters
    ----------
    path : str or None
        Original image path. Used to derive the directory (if ``output_path``
        is None) and the name (if ``base_name`` is None).
    output_path : str or None
        Output **directory** (created if missing). If None, the directory of ``path``.
    format : str or None
        Image format, with or without dot (default ``'jpg'``).
    base_name : str or None
        File name without extension. If None, taken from ``path``.
    """
    try:
        if output_path is not None and os.path.splitext(str(output_path))[1].lower() in valid_extensions:
            raise ValueError(
                f"output_path must be a directory, not a file: {str(output_path)!r}. "
                "Use base_name and format to set the file name."
            )

        if (output_path is None or base_name is None) and not path:
            raise ValueError("No path provided and no original image reference available")

        out_dir = output_path if output_path is not None else os.path.dirname(path)
        if base_name is None:
            base_name = os.path.splitext(os.path.basename(path))[0]

        ext = (format or "").strip().lower().lstrip(".") or "jpg"
        if f".{ext}" not in valid_extensions:
            raise ValueError(
                f"Unsupported format {format!r}. Valid: {sorted(e[1:] for e in valid_extensions)}"
            )

        full_path = _ensure_dir_exists(os.path.join(out_dir, f"{base_name}.{ext}"))

        if ext in ("jpg", "jpeg"):
            params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        elif ext == "png":
            params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
        else:
            params = []

        if not cv2.imwrite(full_path, img, params):
            raise ValueError(f"Could not write image: {full_path!r}")

        if verbose:
            print(f"– Image saved at: {full_path}")

    except Exception as e:
        raise RuntimeError(f"– Error saving image: {e}") from e

def _resolve_output(input_path, base_name=None, output_dir=None):
    """Return (output_dir, stem). No suffixes, no extensions."""
    if output_dir is None:
        if not input_path:
            raise ValueError("No path provided and no original image reference available")
        output_dir = os.path.dirname(input_path)
    if base_name is None:
        if not input_path:
            raise ValueError("No path provided and no original image reference available")
        base_name = os.path.splitext(detect_img_name(input_path))[0]
    return output_dir, base_name

def _format_output_path(
    input_path: str,
    base_name: str,
    suffix: str,
    output_path: Optional[str] = None,
) -> Tuple[str, str]:

    if output_path is None:
        output_path = os.path.dirname(input_path)

    if base_name is None:
        name = detect_img_name(input_path)
        name = os.path.splitext(name)[0]
        base_name = name + suffix
    else:
        base_name = base_name + suffix

    return output_path, base_name


def _to_df(obj) -> pd.DataFrame:
    """Conversion to DataFrame."""
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        return obj
    # list[dict], dict, list, etc.
    try:
        return pd.DataFrame(obj)
    except Exception:
        return pd.DataFrame()

# For fruit_morphology
def _save_results(
    morph_df: pd.DataFrame,
    color_df: pd.DataFrame,
    base_path: str,
    sep: str,
    verbose: bool,
    require_morph: bool = False,
    require_color: bool = False,
) -> None:
    if require_morph and morph_df.empty:
        raise ValueError("No morphology results available to save")
    if require_color and color_df.empty:
        raise ValueError("No color results available to save")

    saved_any = False
    saved_any |= _save_df(
        morph_df,
        f"{base_path}_morphology_results.csv",
        "Morphology",
        sep=sep,
        verbose=verbose)

    saved_any |= _save_df(
        color_df,
        f"{base_path}_color_results.csv",
        "Color", sep=sep,
        verbose=verbose)

    if not saved_any:
        raise ValueError("No morphology or color results available to save")
