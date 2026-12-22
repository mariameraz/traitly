import numpy as np
import pandas as pd

from pandas.testing import assert_frame_equal
from traitly.fruit_phenotyping.morphology.analysis import analyze_fruits_morphology
from traitly.fruit_phenotyping.results_image import ResultsImage

def test_annotation_does_not_change_metrics():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    original_img = img.copy()
    contour = np.array([[[50, 50]], [[130, 50]], [[130, 130]], [[50, 130]]], dtype=np.int32)

    kwargs = {
        "img": img,
        "contours": [contour],
        "fruit_locule_map": {0: []},
        "px_per_cm": None,
        "img_name": "test.jpg",
        "label_text": "test",
        "analyze_internal": False,
        "plot": False
    }

    annotated = analyze_fruits_morphology(**kwargs, annotate=True)
    not_annotated = analyze_fruits_morphology(**kwargs, annotate=False)

    assert annotated.morphology_image is not None
    assert not_annotated.morphology_image is None
    assert len(annotated.morphology_results) == 1

    assert_frame_equal(
        pd.DataFrame(annotated.morphology_results),
        pd.DataFrame(not_annotated.morphology_results),
        check_exact=True)

    np.testing.assert_array_equal(img, original_img)


def test_annotation_disabled_skips_drawing(monkeypatch):
    def unexpected_call(*args, **kwargs):
        raise AssertionError("Annotation should be disabled")

    monkeypatch.setattr("traitly.fruit_phenotyping.morphology.analysis.annotate_fruit", unexpected_call)

    img = np.zeros((200, 200, 3), dtype=np.uint8)
    contour = np.array([[[50, 50]], [[130, 50]], [[130, 130]], [[50, 130]]], dtype=np.int32)

    results = analyze_fruits_morphology(
        img=img,
        contours=[contour],
        fruit_locule_map={0: []},
        px_per_cm=None,
        img_name="test.jpg",
        label_text="test",
        analyze_internal=False,
        annotate=False,
        plot=False)

    assert len(results.morphology_results) == 1
    assert results.morphology_image is None


def test_results_without_annotated_image(tmp_path):
    results = ResultsImage(
        res_img=None,
        morphology_results=[{"fruit_id": 1, "fruit_area_px2": 100.0}])

    assert results.morphology_image is None
    assert results.color_image is None

    results.save_csv(
        output_path=tmp_path,
        base_name="test",
        verbose=False)
    assert (tmp_path / "test_morphology_results.csv").exists()


def test_morphology_image_does_not_initialize_color_image():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    results = ResultsImage(res_img=img)

    assert results.morphology_image is img
    assert results.color_image is None


def test_auto_image_prioritizes_morphology():
    morph_img = np.zeros((100, 100, 3), dtype=np.uint8)
    color_img = np.ones((100, 100, 3), dtype=np.uint8)
    results = ResultsImage(res_img=morph_img)
    results.color_image = color_img

    assert results._resolve_img_to_save("auto") is morph_img
    assert results._resolve_img_to_save("color") is color_img
    assert results._resolve_img_to_save("morphology") is morph_img


def test_auto_image_uses_color_when_morphology_is_missing():
    color_img = np.zeros((100, 100, 3), dtype=np.uint8)
    results = ResultsImage(res_img=None)
    results.color_image = color_img
    assert results._resolve_img_to_save("auto") is color_img
