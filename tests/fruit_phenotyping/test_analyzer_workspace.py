# tests/fruit_phenotyping/_analyzer/test_analyzer_workspace.py

from traitly.fruit_phenotyping._analyzer.workspace import AnalysisWorkspace
import numpy as np

def test_active_mask_prefers_locules():
    ws = AnalysisWorkspace(mask_fruit=np.zeros((2, 2)), mask_locules=np.ones((2, 2)))
    assert ws.active_mask is ws.mask_locules

def test_active_mask_falls_back_to_fruit():
    ws = AnalysisWorkspace(mask_fruit=np.zeros((2, 2)))
    assert ws.active_mask is ws.mask_fruit
