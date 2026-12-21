# tests/fruit_phenotyping/test_results_image.py

# ============================================================================
# STANDARD
# ============================================================================
#
import os

# ============================================================================
# THIRD-PARTY
# ============================================================================
import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock

# ============================================================================
# INTERNAL
# ============================================================================
from traitly.fruit_phenotyping.results_image import ResultsImage


@pytest.fixture
def sample_img():
    return np.zeros((10, 10, 3), dtype=np.uint8)

def test_resolve_img_to_save_explicit_morphology(sample_img):
    ri = ResultsImage(sample_img)
    assert ri._resolve_img_to_save(image_type="morphology") is ri.morphology_image

def test_resolve_img_to_save_explicit_color(sample_img):
    ri = ResultsImage(sample_img)
    ri.color_image = sample_img.copy()

    assert ri._resolve_img_to_save(image_type="color") is ri.color_image

def test_resolve_img_to_save_invalid_type(sample_img):
    ri = ResultsImage(sample_img)
    with pytest.raises(ValueError):
        ri._resolve_img_to_save(image_type="bad")

def test_resolve_img_to_save_auto_prefers_morph(sample_img):
    ri = ResultsImage(
        sample_img,
        morphology_results=[{"a": 1}],
        color_results=[{"b": 2}])
    ri.color_image = sample_img.copy()
    assert ri._resolve_img_to_save(image_type="auto") is ri.morphology_image

def test_resolve_img_to_save_auto_falls_back_to_color(sample_img):
    ri = ResultsImage(
        res_img=None,
        color_results=[{"a": 1}])
    ri.color_image = sample_img
    assert ri._resolve_img_to_save(image_type="auto") is ri.color_image

@patch("traitly.fruit_phenotyping.results_image._save_img")
def test_save_img_calls_save(mock_save, sample_img):
    ri = ResultsImage(sample_img, path="/tmp/original.jpg")
    ri.save_img()
    mock_save.assert_called_once()

@patch("traitly.fruit_phenotyping.results_image._save_df")
@patch("traitly.fruit_phenotyping.results_image._save_img")
def test_save_all_calls_all_savers(mock_save_img, mock_save_df, sample_img):
    ri = ResultsImage(sample_img, morphology_results=[{"a": 1}], path="/tmp/original.jpg")
    ri.save_all()
    assert mock_save_img.called
    assert mock_save_df.call_count == 2

@patch("traitly.fruit_phenotyping.results_image._save_img")
def test_save_all_wraps_exceptions(mock_save_img, sample_img):
    mock_save_img.side_effect = RuntimeError("boom")
    ri = ResultsImage(sample_img, morphology_results=[{"a": 1}], path="/tmp/original.jpg")
    with pytest.raises(RuntimeError, match="boom"):
        ri.save_all()

@patch("traitly.fruit_phenotyping.results_image._save_results")
def test_save_csv_invalid_mode_raises(mock_save, sample_img, tmp_path):
    ri = ResultsImage(sample_img, path=str(tmp_path / "img.jpg"))
    with pytest.raises(ValueError):
        ri.save_csv(data="not_a_mode")

@patch("traitly.fruit_phenotyping.results_image._save_results")
def test_save_csv_morphology_mode(mock_save, sample_img, tmp_path):
    ri = ResultsImage(sample_img, morphology_results=[{"a": 1}], path=str(tmp_path / "img.jpg"))
    ri.save_csv(data="morphology")
    mock_save.assert_called_once()
    args, kwargs = mock_save.call_args
    assert kwargs.get("require_morph") is True

def test_save_img_writes_real_file(sample_img, tmp_path):
    ri = ResultsImage(sample_img, path=str(tmp_path / "original.jpg"))
    ri.save_img()
    assert (tmp_path / "original_processed.jpg").exists()

def test_save_csv_morphology_writes_real_file(sample_img, tmp_path):
    ri = ResultsImage(
        sample_img,
        morphology_results=[{"a": 1}],
        path=str(tmp_path / "original.jpg"),
    )
    ri.save_csv(data="morphology")
    assert (tmp_path / "original_morphology_results.csv").exists()


def test_save_csv_both_writes_both_files(sample_img, tmp_path):
    ri = ResultsImage(
        sample_img,
        morphology_results=[{"a": 1}],
        color_results=[{"b": 2}],
        path=str(tmp_path / "original.jpg"),
    )
    ri.save_csv(data="both")
    assert (tmp_path / "original_morphology_results.csv").exists()
    assert (tmp_path / "original_color_results.csv").exists()


def test_save_all_writes_real_files(sample_img, tmp_path):
    ri = ResultsImage(
        sample_img,
        morphology_results=[{"a": 1}],
        color_results=[{"b": 2}],
        path=str(tmp_path / "original.jpg"),
    )
    ri.save_all()
    assert (tmp_path / "original_processed.jpg").exists()
    assert (tmp_path / "original_morphology_results.csv").exists()
    assert (tmp_path / "original_color_results.csv").exists()

def test_save_all_image_only_still_saves_image(sample_img, tmp_path):
    ri = ResultsImage(sample_img, path=str(tmp_path / "original.jpg"))
    ri.save_all()
    assert (tmp_path / "original_processed.jpg").exists()
    assert not (tmp_path / "original_morphology_results.csv").exists()
    assert not (tmp_path / "original_color_results.csv").exists()

def test_init_does_not_copy_image_for_color(sample_img):
    ri = ResultsImage(sample_img)

    assert ri.morphology_image is sample_img
    assert ri.color_image is None

def test_init_accepts_none_image():
    ri = ResultsImage(
        res_img=None,
        morphology_results=[{"fruit_id": 1}])

    assert ri.morphology_image is None
    assert ri.color_image is None
    assert len(ri.morphology_results) == 1

def test_resolve_img_to_save_raises_when_color_image_missing(sample_img):
    ri = ResultsImage(sample_img)
    with pytest.raises(RuntimeError, match="No image available"):
        ri._resolve_img_to_save(image_type="color")
