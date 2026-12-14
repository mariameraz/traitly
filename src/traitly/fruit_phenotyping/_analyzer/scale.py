# traitly/fruit_phenotyping/analyzer/scale.py

"""
Scale calibration for fruit images.

Computes the pixel-to-centimetre factor, either from known physical
dimensions of the image area or by detecting a size reference
object (YOLO). These are plain functions: they receive an image and return
a :class:`ScaleInfo`.

Includes:
    - calibrate_scale()
    -
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from traitly.utils.calibration import px_cm_density

_DEFAULT_DIAMETER_CM = 2.5

@dataclass(frozen=True, eq=False)
class ScaleInfo:
    """
    Result of the scale calibration.

    ``eq=False`` because ``annotated_img`` is an array: comparing two
    instances by value would be ambiguous, so they compare by identity.

    Attributes
    ----------
    px_per_cm : float or None
        Pixels per centimetre, or None if no scale is available (measurements
        will then be in pixels).
    ref_roi : list or None
        Contours of the detected size reference, or None if none was used.
    annotated_img : np.ndarray
        Copy of the input image. It carries the reference annotations drawn
        by :func:`~traitly.utils.calibration.px_cm_density` when detection ran.
    """

    px_per_cm: Optional[float]
    ref_roi: Optional[list]
    annotated_img: np.ndarray


def calibrate_scale(
    img: np.ndarray,
    *,
    width_cm: Optional[float] = None,
    length_cm: Optional[float] = None,
    diameter_cm: Optional[float] = None,
    fixed_px_per_cm: Optional[float] = None,
    skip_yolo: bool = False,
    confidence: float = 0.6,
    font_size: int = 3,
    verbose: bool = True,

) -> ScaleInfo:
    """
    Calculate the pixel-to-centimetre factor of an image.

    Three possible outcomes, in this order:

    1. ``width_cm`` and ``length_cm`` given: the scale is derived
        geometrically, assuming the image frames exactly an area of
        ``width_cm`` x ``length_cm``. No detection runs.
    2. ``skip_yolo=True``: no detection and no scale; measurements are
        returned in pixels.
    3. Otherwise, a size reference is detected with
        :func:`~traitly.utils.calibration.px_cm_density`.

    Parameters
    ----------
    img : np.ndarray
        BGR image.
    width_cm : float or None, optional
        Physical width of the photographed area in centimetres. Must be given
        together with ``length_cm``. Default is None.
    length_cm : float or None, optional
        Physical length of the photographed area in centimetres. Must be
        given together with ``width_cm``. Default is None.
    diameter_cm : float or None, optional
        Known diameter of the reference object. Defaults to 2.5 cm if not
        provided. Only used when the reference is detected.
    fixed_px_per_cm : float or None, optional
        Known pixel-to-centimetre factor, used as-is. Useful to apply the
        same scale to every image in a batch. Cannot be combined with
        width_cm/length_cm. Default is None.
    skip_yolo : bool, optional
        If True, skip the reference detection. Default is False.
    confidence : float, optional
        Minimum detection confidence for the reference. Default is 0.6.
    font_size : int, optional
        Font size for the annotations drawn on the image. Default is 3.
    verbose : bool, optional
        If True, print calibration results. Default is True.

    Returns
    -------
    ScaleInfo
        Scale factor, reference contours and annotated image copy.

    Raises
    ------
    ValueError
        If only one of ``width_cm`` and ``length_cm`` is provided.
    """
    if (width_cm is not None) != (length_cm is not None):
        raise ValueError("Both width_cm and length_cm are required")

    if width_cm is not None:
        if width_cm <= 0 or length_cm <= 0:
            raise ValueError("width_cm and length_cm must be > 0")
        if length_cm < width_cm:
            raise ValueError(
                f"length_cm ({length_cm}) must be greater than or equal to "
                f"width_cm ({width_cm}). Please swap the values so that length_cm "
                "refers to the longer side."
            )

    if fixed_px_per_cm is not None:
        if fixed_px_per_cm <= 0:
            raise ValueError("Fixed px_per_cm must be > 0")
        if width_cm is not None:
            raise ValueError(
                "Use either fixed px_per_cm or width_cm/length_cm, not both"
            )


    if verbose:
        print("\n" + "=" * 55)
        print("★ REFERENCE SIZE:")
        print("=" * 55)


    using_default_diameter = diameter_cm is None

    if using_default_diameter:
        diameter_cm = _DEFAULT_DIAMETER_CM

    h, w = img.shape[:2]
    annotated_img = img.copy()
    px_per_cm = None
    ref_roi = None


    if fixed_px_per_cm is not None:
        px_per_cm = float(fixed_px_per_cm)
        if verbose:
            print("> Size reference detection: SKIPPED (fixed px/cm provided).")
    elif width_cm and length_cm:
        # 1. Geometric scale from known physical dimensions
        px_per_cm = np.sqrt((w * h) / (width_cm * length_cm))
        if verbose:
            print("> Size reference detection: SKIPPED (physical dimensions provided).")

    elif skip_yolo:
        # 2. No scale: measurements will be in pixels
        if verbose:
            print("> Size reference detection: SKIPPED (skip_yolo=True).")

    else:
        # 3. Detect the size reference.
        # Here width_cm and length_cm are always None (any other combination
        # was handled above).
        px_per_cm, annotated_img, ref_roi = px_cm_density(
            annotated_img,
            confidence_threshold=confidence,
            plot=False,
            font_size=font_size,
            verbose=verbose,
            width_cm=width_cm,
            length_cm=length_cm,
            diameter_cm=diameter_cm,
        )

    if verbose:
        if ref_roi is not None:
            if using_default_diameter:
                print("\nNote: Default reference diameter (2.5 cm) applied.")
                print("        Specify diameter_cm to override this value.")
        elif width_cm and length_cm:
            print("\n> Using provided physical dimensions:")
            print(f"    - width_cm:  {width_cm} cm")
            print(f"    - length_cm: {length_cm} cm")
            print(
                f"\n        . ݁₊ ⊹ . ݁ ⟡ ݁ px/cm density: {px_per_cm:.2f} ⟡ ݁ . ⊹ ₊ ݁."
            )
        elif fixed_px_per_cm is not None:
            print(f"\n> Using provided px/cm: {px_per_cm:.2f}")
            print("\nNote: If these session parameters are used for batch analysis,")
            print("        the same px/cm will be applied to all images.")
        else:
            print(
                "\n        . ݁₊ ⊹ . ݁ ⟡ ݁ Measurements will be returned in PIXEL units ⟡ ݁ . ⊹ ₊ ݁."
            )

    return ScaleInfo(px_per_cm=px_per_cm, ref_roi=ref_roi, annotated_img=annotated_img)
