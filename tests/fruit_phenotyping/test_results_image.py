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
import cv2

# ============================================================================
# INTERNAL
# ============================================================================
from traitly.fruit_phenotyping.results_image import ResultsImage


@pytest.fixture
def sample_img():
    return np.zeros((10, 10, 3), dtype=np.uint8)

def test_init_defaults(sample_img):
    ri = ResultsImage(sample_img)
    assert ri.morphology_results == []
    assert ri.color_results == []
    assert ri.path is None

def test_init_copies_image_for_color(sample_img):
    ri = ResultsImage(sample_img)
    ri.color_image[0, 0, 0] = 255
    assert ri.morphology_image[0, 0, 0] == 0

def test_init_raises_on_none_image():
    with pytest.raises(ValueError):
        ResultsImage(None)

def test_resolve_img_to_save_explicit_morphology(sample_img):
    ri = ResultsImage(sample_img)
    ri._resolve_img_to_save(image_type="morphology")
    assert ri._img_to_save is ri.morphology_image

def test_resolve_img_to_save_explicit_color(sample_img):
    ri = ResultsImage(sample_img)
    ri._resolve_img_to_save(image_type="color")
    assert ri._img_to_save is ri.color_image


def test_resolve_img_to_save_invalid_type(sample_img):
    ri = ResultsImage(sample_img)
    with pytest.raises(ValueError):
        ri._resolve_img_to_save(image_type="bad")


def test_resolve_img_to_save_auto_prefers_morph(sample_img):
    ri = ResultsImage(sample_img, morphology_results=[{"a": 1}])
    ri._resolve_img_to_save(image_type="auto")
    assert ri._img_to_save is ri.morphology_image

def test_resolve_img_to_save_auto_falls_back_to_color(sample_img):
    ri = ResultsImage(sample_img, color_results=[{"a": 1}])
    ri._resolve_img_to_save(image_type="auto")
    assert ri._img_to_save is ri.color_image

@patch("traitly.fruit_phenotyping.results_image._format_output_path", side_effect=Exception("boom"))
def test_save_all_wraps_exceptions(sample_img):
    ri = ResultsImage(sample_img, path="/tmp/original.jpg")
    with pytest.raises(RuntimeError):
        ri.save_all()

def test_get_base_path_no_path_no_original_raises(sample_img):
    ri = ResultsImage(sample_img)
    with pytest.raises(ValueError):
        ri._get_base_path(None, "results")

def test_get_base_path_uses_original_path(sample_img):
    ri = ResultsImage(sample_img, path="/tmp/imgs/original.jpg")
    base = ri._get_base_path(None, "results")
    assert base == os.path.join("/tmp/imgs", "results")

def test_get_base_path_invalid_extension(tmp_path, sample_img):
    ri = ResultsImage(sample_img)
    bad_file = tmp_path / "out.txt"
    with pytest.raises(ValueError):
        ri._get_base_path(str(bad_file), "results")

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


# tests/fruit_phenotyping/test_results_image.py  (agregar al final)

@pytest.fixture
def real_ri(tmp_path):
    src = tmp_path / "fruit_01.jpg"
    src.touch()
    img = np.random.default_rng(0).integers(0, 255, (20, 30, 3), dtype=np.uint8)
    ri = ResultsImage(
        img,
        morphology_results=[{"fruit_id": 1, "fruit_area": 1.0},
                            {"fruit_id": 2, "fruit_area": 2.0}],
        color_results=[{"fruit_id": 1, "L": 50},
                       {"fruit_id": 2, "L": 60}],
        path=str(src),
    )
    return ri

class TestSaveIntegration:
    def test_save_img_default_goes_next_to_original(self, real_ri, tmp_path):
        real_ri.save_img(verbose=False)
        assert (tmp_path / "fruit_01_processed.jpg").exists()

    def test_save_img_png_has_single_extension(self, real_ri, tmp_path):
        out = tmp_path / "out"
        real_ri.save_img(output_path=str(out), format="png", verbose=False)
        assert os.listdir(out) == ["fruit_01_processed.png"]

    def test_save_img_custom_base_name(self, real_ri, tmp_path):
        real_ri.save_img(output_path=str(tmp_path / "o"), base_name="mine", verbose=False)
        assert os.listdir(tmp_path / "o") == ["mine_processed.jpg"]

    def test_save_img_image_type_color_saves_color_image(self, real_ri, tmp_path):
        real_ri.color_image[:] = 7
        real_ri.save_img(output_path=str(tmp_path / "o"), format="png",
                         image_type="color", verbose=False)
        saved = cv2.imread(str(tmp_path / "o" / "fruit_01_processed.png"))
        np.testing.assert_array_equal(saved, real_ri.color_image)

    def test_save_all_creates_exactly_three_files(self, real_ri, tmp_path):
        out = tmp_path / "all"
        real_ri.save_all(output_dir=str(out), verbose=False)
        assert sorted(os.listdir(out)) == [
            "fruit_01_color_results.csv",
            "fruit_01_morphology_results.csv",
            "fruit_01_processed.jpg",
        ]

    def test_save_methods_are_silent_when_not_verbose(self, real_ri, tmp_path, capsys):
        real_ri.save_img(output_path=str(tmp_path / "a"), verbose=False)
        real_ri.save_all(output_dir=str(tmp_path / "b"), verbose=False)
        assert capsys.readouterr().out == ""
