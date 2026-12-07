# tests/fruit_phenotyping/_analyzer/test_analyzer_label.py

import numpy as np
import traitly.fruit_phenotyping._analyzer.label as label_mod
from traitly.fruit_phenotyping._analyzer.label import detect_label_info

IMG = np.zeros((20, 20, 3), dtype=np.uint8)

def _no_roi(monkeypatch):
    monkeypatch.setattr(label_mod, "detect_label_box_yolo", lambda **kw: None)
    monkeypatch.setattr(label_mod, "detect_label_box", lambda **kw: None)

def test_reuses_known_text(monkeypatch, capsys):
    _no_roi(monkeypatch)
    info = detect_label_info(IMG, detect_text=True, known_text="ALREADY")
    assert info.text == "ALREADY"

def test_skip_qr_prints_skipped(monkeypatch, capsys):
    _no_roi(monkeypatch)
    detect_label_info(IMG, detect_text=True, skip_qr=True)
    assert "QR detection: SKIPPED" in capsys.readouterr().out

def test_qr_text(monkeypatch):
    _no_roi(monkeypatch)
    monkeypatch.setattr(label_mod, "detect_qr", lambda img: "QR_TEXT")
    assert detect_label_info(IMG, detect_text=True, verbose=False).text == "QR_TEXT"

def test_roi_fallback_to_classical(monkeypatch):
    box = [{"x": 1, "y": 1, "width": 5, "height": 5}]
    monkeypatch.setattr(label_mod, "detect_label_box_yolo", lambda **kw: None)
    monkeypatch.setattr(label_mod, "detect_label_box", lambda **kw: box)
    assert detect_label_info(IMG, verbose=False).roi == box

def test_no_text_final_message(monkeypatch, capsys):
    _no_roi(monkeypatch)
    monkeypatch.setattr(label_mod, "detect_qr", lambda img: None)
    info = detect_label_info(IMG, detect_text=True)
    assert info.text == "No detected"
