# traitly/fruit_phenotyping/analyzer/label.py

"""
Label detection for fruit images.

Finds the label region (YOLO first, classical detector as fallback) and,
optionally, reads its text (QR code first, OCR as the slower fallback).
These are plain functions: they receive an image and return a
:class:`LabelInfo`.

Includes:
    - detect_label_roi()
    - _downscale()
    - _read_ocr()
    - _read_qr()
    - detect_label_info()
"""

import contextlib
import io
import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from traitly.utils.label import (
    detect_label_box,
    detect_label_box_yolo,
    detect_label_text,
    detect_qr,
)

_NO_TEXT = "No detected"

_YOLO_CONF = 0.4
_QR_MAX_SIDE = 1300 # px


@dataclass(frozen=True)
class LabelInfo:
    """
    Result of the label detection.

    Attributes
    ----------
    text : str
        Text read from the label, or ``"No detected"``.
    roi : list of dict or None
        Label boxes, each with ``x``, ``y``, ``width`` and ``height`` keys,
        or None if no label region was found.
    """
    text: str
    roi: Optional[list]

def detect_label_roi(img: np.ndarray) -> Optional[list]:
    """
    Detect the label region: YOLO model first, classical detector as fallback.

    Parameters
    ----------
    img : np.ndarray
        BGR image.

    Returns
    -------
    list of dict or None
        Label boxes, or None if nothing was found.
    """
    roi = detect_label_box_yolo(img=img, plot=False, conf=_YOLO_CONF)
    if not roi:
        roi = detect_label_box(img=img, verbose=False, plot=False)
    return roi if roi else None

def _downscale(img: np.ndarray, ref_h: int, ref_w: int) -> np.ndarray:
    """
    Reduce ``img`` size so that the longest side of the *reference* size is at
    most ``_QR_MAX_SIDE`` (1300 px by default). The scale factor comes from ``ref_h``/``ref_w``
    (the full image), and is applied to ``img``.
    """
    longest = max(ref_h, ref_w)
    if longest <= _QR_MAX_SIDE:
        return img
    scale = _QR_MAX_SIDE / longest
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

def _read_qr(img: np.ndarray, roi: Optional[list]) -> Optional[str]:
    """Look for a QR inside each label box first, then in the whole image."""
    h, w = img.shape[:2]
    text = None

    for box in roi or []:
        x1 = max(0, int(box["x"]))
        y1 = max(0, int(box["y"]))
        x2 = min(w, int(box["x"] + box["width"]))
        y2 = min(h, int(box["y"] + box["height"]))

        if x2 <= x1 or y2 <= y1:
            continue

        text = detect_qr(img=_downscale(img[y1:y2, x1:x2], h, w))
        if text:
            break

    # Fallback: no QR inside the boxes, or no boxes were detected
    if not text:
        text = detect_qr(img=_downscale(img, h, w))

    return text

def _read_ocr(
    img: np.ndarray,
    roi: list,
    languages: Sequence[str],
    blur: Tuple[int, int],
    gpu: bool,
) -> Optional[str]:
    """Run OCR on the label boxes, silencing the library's own prints."""
    with contextlib.redirect_stdout(io.StringIO()):
        return detect_label_text(
            img=img,
            label_roi=roi,
            language=list(languages),
            blur_label=blur,
            verbose=False,
            gpu=gpu,
        )

def detect_label_info(
    img: np.ndarray,
    *,
    detect_text: bool = False,
    languages: Sequence[str] = ("es", "en"),
    blur: Tuple[int, int] = (11, 11),
    gpu: bool = False,
    skip_qr: bool = False,
    known_text: Optional[str] = None,
    verbose: bool = True,
    deprecated: bool = False
) -> LabelInfo:
    """
    Detect the label region and, optionally, its text.

    The region is always detected, since later steps use it to exclude the
    label from fruit detection. Text detection only runs when
    ``detect_text=True``:

    1. QR code (skipped if ``skip_qr=True``).
    2. OCR, only if a region was found and the QR gave no text. OCR is the
        slow step, so it never runs unless requested.

    Parameters
    ----------
    img : np.ndarray
        BGR image.
    detect_text : bool, optional
        If True, also read the label text. Default is False.
    languages : sequence of str, optional
        OCR language codes. Default is ``("es", "en")``.
    blur : tuple of int, optional
        Gaussian blur kernel size applied before OCR. Default is (11, 11).
    gpu : bool, optional
        If True, use GPU acceleration for OCR. Default is False.
    skip_qr : bool, optional
        If True, skip QR detection. Default is False.
    known_text : str or None, optional
        Text detected in a previous call. If given (and not ``"No detected"``)
        and ``detect_text=True``, it is reused instead of detecting again.
    verbose : bool, optional
        If True, print detection results. Default is True.

    Returns
    -------
    LabelInfo
        Label text (``"No detected"`` if none) and label region.
    """
    if verbose:
        print("\n" + "=" * 55)
        print("★ LABEL DETECTION:")
        print("=" * 55)

    # 1. Region: always detected
    roi = detect_label_roi(img)
    if verbose:
        print(f"> Label ROI: {'detected' if roi else 'not found'}")

    # 2. Text is optional
    if not detect_text:
        if verbose:
            if deprecated:
                print("> Label text detection: SKIPPED (detect_label=False)")
            else:
                print("> Label text detection: SKIPPED (detect_text=False)")

        return LabelInfo(_NO_TEXT, roi)

    # 3. Reuse text that was already detected
    if known_text and known_text != _NO_TEXT:
        if verbose:
            print(f"> Label text: {known_text}")
        return LabelInfo(known_text, roi)

    text = None

    # 4. First option: QR (fast)
    if not skip_qr:
        t0 = time.perf_counter()
        text = _read_qr(img, roi)
        if verbose and text:
            print(f"> QR Code detected: {text} ({time.perf_counter() - t0:.2f}s)")
    elif verbose:
        print("> QR detection: SKIPPED")

    # 5. Second option: OCR (slow). Only with a region, to avoid reading the
    #    whole image
    if roi and not text:
        t0 = time.perf_counter()
        text = _read_ocr(img, roi, languages, blur, gpu)
        if verbose and text:
            print(
                f"> Label text detected: {text}   (OCR: {time.perf_counter() - t0:.2f}s)"
            )

    # 6. Final fallback
    if not text:
        text = _NO_TEXT
        if verbose:
            print("> No label text detected.")

    return LabelInfo(text, roi)
