#tests/utils/test_label.py

# ============================================================================
# STANDARD LIBRARY
# ============================================================================
import types
import sys
import textwrap
from unittest.mock import MagicMock, patch
from pathlib import Path

# ============================================================================
# THIRD-PARTY
# ============================================================================
import cv2
import numpy as np
import pytest

# ============================================================================
# INTERNAL
# ============================================================================
from traitly.utils.label import detect_qr
import traitly.utils.label as _mod

# Define input image
img_path = Path(__file__).parent.parent / "data" / "internal" / "img_test_1.jpg"
qr_text = "DP14-106"

@pytest.fixture(scope="session")
def qr_bgr():
    img = cv2.imread(str(img_path))
    assert img is not None, f"Could not load: {img_path}"
    return img

@pytest.fixture(scope="session")
def qr_gray(qr_bgr):
    return cv2.cvtColor(qr_bgr, cv2.COLOR_BGR2GRAY)

def test_raises_when_no_args():
    with pytest.raises(ValueError, match="Either img or img_path"):
        detect_qr()

def test_raises_when_invalid_path():
    with pytest.raises(ValueError, match="Could not load image"):
        detect_qr(img_path="/nonexistent/qr.png")

def test_decode_bgr_array(qr_bgr):
    assert detect_qr(img=qr_bgr) == qr_text

def test_decode_grayscale_array(qr_gray):
    assert detect_qr(img=qr_gray) == qr_text

def test_decode_from_file():
    assert detect_qr(img_path=str(img_path)) == qr_text

def test_no_qr_returns_falsy():
    blank = np.full((200, 200, 3), 255, dtype=np.uint8)
    assert not detect_qr(img=blank)

def test_zxing_returns_first_result(qr_bgr):
    first, second = MagicMock(), MagicMock()
    first.text, second.text = qr_text, "other"
    with patch.object(_mod.zxingcpp, "read_barcodes", return_value=[first, second]) as rb:
        assert detect_qr(img=qr_bgr) == qr_text
    rb.assert_called_once()

def test_zxing_empty_list_returns_none(qr_bgr):
    with patch.object(_mod.zxingcpp, "read_barcodes", return_value=[]) as rb:
        assert detect_qr(img=qr_bgr) is None
    rb.assert_called_once()

def test_zxing_receives_grayscale_for_color_input(qr_bgr):
    with patch.object(_mod.zxingcpp, "read_barcodes", return_value=[]) as rb:
        detect_qr(img=qr_bgr)
    gray_arg = rb.call_args.args[0]
    assert gray_arg.ndim == 2
