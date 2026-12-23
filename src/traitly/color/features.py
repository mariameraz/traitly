# traitly/color/features.py

# Standard
from typing import Dict, Tuple, Optional

# Third party
import cv2
import numpy as np
from scipy.stats import circmean, circstd

def normalize_lab_values(l_values: np.ndarray,
                         a_values: np.ndarray,
                         b_values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize raw OpenCV Lab channel values to standard ranges.

    Rescales L to [0, 100] and a, b channels to [-128, 127].

    Parameters
    ----------
    l_values : np.ndarray
        Raw L channel values in the OpenCV range [0, 255].
    a_values : np.ndarray
        Raw a channel values in the OpenCV range [0, 255].
    b_values : np.ndarray
        Raw b channel values in the OpenCV range [0, 255].

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        Normalized (L, a, b) arrays as float32.
    """
    l_values = l_values.astype(np.float32)
    a_values = a_values.astype(np.float32)
    b_values = b_values.astype(np.float32)

    # Rescale L to 0-100, a and b to -128 to 127
    l_normalized = (l_values * 100.0) / 255.0
    a_normalized = a_values - 128.0
    b_normalized = b_values - 128.0

    return l_normalized, a_normalized, b_normalized


def normalize_hsv_values(h_values: np.ndarray,
                         s_values: np.ndarray,
                         v_values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize raw OpenCV HSV channel values to standard ranges.

    Converts H from [0, 180] to [0, 360] degrees, and S, V from
    [0, 255] to [0, 100].

    Parameters
    ----------
    h_values : np.ndarray
        Raw hue values in the OpenCV range [0, 180].
    s_values : np.ndarray
        Raw saturation values in the OpenCV range [0, 255].
    v_values : np.ndarray
        Raw value/brightness values in the OpenCV range [0, 255].

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        Normalized (H, S, V) arrays as float32.
    """
    h_values = h_values.astype(np.float32)
    s_values = s_values.astype(np.float32)
    v_values = v_values.astype(np.float32)

    # Convert H from 0-180 to 0-360
    h_normalized = h_values * 2.0
    # Convert S and V to 0-100 range
    s_normalized = (s_values / 255.0) * 100.0
    v_normalized = (v_values / 255.0) * 100.0

    return h_normalized, s_normalized, v_normalized


def circular_mean_and_std_hue(
    hue_values: np.ndarray,
    hue_degree_values: Optional[np.ndarray] = None
) -> tuple[float, float]:
    """
    Calculate the circular mean and standard deviation of hue values.

    Uses circular statistics to correctly handle the angular wrap-around
    of hue (e.g., values near 0° and 360° are treated as close).

    Parameters
    ----------
    hue_values : np.ndarray
        Raw hue values in the OpenCV range [0, 180]. Used when
        ``hue_degree_values`` is not provided.
    hue_degree_values : np.ndarray, optional
        Hue values already converted to degrees [0, 360]. If provided,
        ``hue_values`` is ignored.

    Returns
    -------
    tuple[float, float]
        Circular mean and circular standard deviation in degrees.
        Returns ``(nan, nan)`` if input is empty or None.
    """

    if hue_values is None or len(hue_values) == 0:
        return np.nan, np.nan
    # Ensure we are always working with [0, 360] degrees
    hue_deg = hue_degree_values.astype(np.float32) if hue_degree_values is not None \
              else hue_values.astype(np.float32) * 2.0

    mean_deg = circmean(hue_deg, high=360.0, low=0.0)
    std_deg  = circstd(hue_deg,  high=360.0, low=0.0)

    return float(mean_deg), float(std_deg)

def extract_color_features(img: np.ndarray,
                            mask: np.ndarray,
                            stat: str = 'mean',
                            color_space: str = 'all',
                            dark_thresh: int = 0
                        ) -> Dict[str, float]:

    """
    Extract summary color statistics from masked pixels of an image.

    Calculates mean or median and standard deviation for each channel
    across the valid (non-dark, non-background) pixels within the mask
    region. Supports RGB, Lab, HSV, and Grayscale color spaces. For HSV,
    hue is summarized using circular statistics.

    Parameters
    ----------
    img : np.ndarray
        Input image in BGR format.
    mask : np.ndarray
        Binary mask where 255 indicates pixels to include.
    stat : str, optional
        Summary statistic to compute. Either ``'mean'`` or ``'median'``.
        Default is ``'mean'``.
    color_space : str, optional
        Color spaces to compute. Either ``'all'`` or a comma-separated
        subset of ``'rgb'``, ``'lab'``, ``'hsv'``, ``'gray'``.
        Default is ``'all'``.

    Returns
    -------
    Dict[str, float]
        Dictionary of color features keyed by channel name and statistic
        suffix (e.g., ``'R_mean'``, ``'R_std'``, ``'L_mean'``, ``'H_mean'``).
        Returns NaN values if no valid pixels are found.

    Raises
    ------
    ValueError
        If ``color_space`` contains invalid entries or ``stat`` is not
        ``'mean'`` or ``'median'``.
    """
    stat = stat.lower().strip()
    color_space = color_space.lower().replace(' ', '')

    if color_space == 'all':
        spaces_to_compute = {'rgb', 'lab', 'hsv', 'gray'}
    else:
        spaces_to_compute = set(color_space.split(','))

    valid_spaces = {'rgb', 'lab', 'hsv', 'gray'}
    if not spaces_to_compute.issubset(valid_spaces):
        invalid = spaces_to_compute - valid_spaces
        raise ValueError(f"Invalid color spaces: {invalid}. Valid options: {valid_spaces}")

    if stat not in {'mean', 'median'}:
        raise ValueError("stat must be 'mean' or 'median'")

    suffix = 'mean' if stat == 'mean' else 'median'

    dark_threshold = dark_thresh
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    valid_mask = (mask == 255) & (gray_img > dark_threshold)

    if not np.any(valid_mask):
        return _get_nan_color_dict(suffix)

    def _agg_1d(v: np.ndarray) -> float:
        return float(np.mean(v)) if stat == 'mean' else float(np.median(v))

    def _agg_2d(v: np.ndarray) -> np.ndarray:
        return np.mean(v, axis=0) if stat == 'mean' else np.median(v, axis=0)

    out: Dict[str, float] = {}

    if 'rgb' in spaces_to_compute:
        bgr_pixels = img[valid_mask].astype(np.float32)  # Nx3
        rgb_pixels = bgr_pixels[:, ::-1]
        rgb_stat = _agg_2d(rgb_pixels)
        out[f'R_{suffix}'] = float(rgb_stat[0])
        out[f'G_{suffix}'] = float(rgb_stat[1])
        out[f'B_{suffix}'] = float(rgb_stat[2])
        rgb_std = np.std(rgb_pixels, axis=0)
        out['R_std'] = float(rgb_std[0])
        out['G_std'] = float(rgb_std[1])
        out['B_std'] = float(rgb_std[2])

    if 'gray' in spaces_to_compute:
        gray_pixels = gray_img[valid_mask].astype(np.float32)
        out[f'Gray_{suffix}'] = _agg_1d(gray_pixels)
        out['Gray_std'] = float(np.std(gray_pixels))

    # Lab normalized
    if 'lab' in spaces_to_compute:
        lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_vals = lab_img[:, :, 0][valid_mask]
        a_vals = lab_img[:, :, 1][valid_mask]
        b_vals = lab_img[:, :, 2][valid_mask]

        l_norm, a_norm, b_norm = normalize_lab_values(l_vals, a_vals, b_vals)

        out[f'L_{suffix}'] = _agg_1d(l_norm)
        out[f'a_{suffix}'] = _agg_1d(a_norm)
        out[f'b_{suffix}'] = _agg_1d(b_norm)
        out['L_std'] = float(np.std(l_norm))
        out['a_std'] = float(np.std(a_norm))
        out['b_std'] = float(np.std(b_norm))

    # Hue in degrees
    if 'hsv' in spaces_to_compute:
        hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h_vals = hsv_img[:, :, 0][valid_mask].astype(np.float32)
        s_vals = hsv_img[:, :, 1][valid_mask].astype(np.float32)
        v_vals = hsv_img[:, :, 2][valid_mask].astype(np.float32)

        s_norm = (s_vals / 255.0) * 100.0
        v_norm = (v_vals / 255.0) * 100.0

        # Circular mean and std for hue
        h_cmean, h_cstd = circular_mean_and_std_hue(hue_values=h_vals)
        out[f'H_{suffix}'] = float(h_cmean)
        out[f'S_{suffix}'] = _agg_1d(s_norm)
        out[f'V_{suffix}'] = _agg_1d(v_norm)
        out['H_std'] = float(h_cstd)
        out['S_std'] = float(np.std(s_norm))
        out['V_std'] = float(np.std(v_norm))

    return out

# Helper function to return NaN dictionary
def _get_nan_color_dict(stat_suffix: str = "mean"
                        ) -> Dict[str, float]:
    """
    Return a color feature dictionary with NaN values.

    Used as a fallback when a mask contains no valid pixels.

    Parameters
    ----------
    stat_suffix : str, optional
        Suffix used for column naming, either ``'mean'`` or ``'median'``.
        Default is ``'mean'``.

    Returns
    -------
    Dict[str, float]
        Dictionary with NaN values for all color channels across RGB,
        Lab, HSV, and Grayscale color spaces.

    """
    return {
        # Pixel stats
        f'R_{stat_suffix}': np.nan, f'G_{stat_suffix}': np.nan, f'B_{stat_suffix}': np.nan,
        f'L_{stat_suffix}': np.nan, f'a_{stat_suffix}': np.nan, f'b_{stat_suffix}': np.nan,
        f'H_{stat_suffix}': np.nan, f'S_{stat_suffix}': np.nan, f'V_{stat_suffix}': np.nan,
        f'Gray_{stat_suffix}': np.nan,

        # Standard deviation:
        'R_std': np.nan, 'G_std': np.nan, 'B_std': np.nan,
        'L_std': np.nan, 'a_std': np.nan, 'b_std': np.nan,
        'H_std': np.nan, 'S_std': np.nan, 'V_std': np.nan,
        'Gray_std': np.nan
    }
