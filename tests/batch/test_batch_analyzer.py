import pytest
import cv2
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from traitly.batch import BatchAnalyzer
from traitly.fruit_phenotyping import FruitExternalAnalyzer
from traitly.batch import BatchAnalyzer, ImageAnalysisResult
from traitly.fruit_phenotyping.analysis_parameters import ExternalFruitAnalyzerParameters

class DummyAnalyzer:

    def __init__(self, path):
        self.path = path

    def process_batch_image(
        self,
        *,
        config,
        annotate=True):

        return ImageAnalysisResult(
            tables={
                "example_results": pd.DataFrame({
                    "value": [10, 20, 30],})
            },
            counts={"objects": 3},
            annotated_image=(cv2.imread(self.path) if annotate else None))


def test_general_batch_analyzer(tmp_path):

    input_dir = tmp_path / "images"
    input_dir.mkdir()

    img = np.zeros((50, 50, 3), dtype=np.uint8)

    cv2.imwrite(str(input_dir / "img1.jpg"), img)
    cv2.imwrite(str(input_dir / "img2.jpg"), img)

    batch = BatchAnalyzer(path=input_dir,
        analyzer_cls=DummyAnalyzer)

    batch.run(num_cores=1, save_images=False, verbose=False)

    results_dir = input_dir / "Results"

    assert batch.counts["objects"] == 6
    assert len(batch.tables["example_results"]) == 6
    assert not batch.errors
    assert (results_dir / "example_results.csv").exists()
    assert (results_dir / "session_report.txt").exists()
    assert not list(results_dir.glob("*_processed.jpg"))


def test_save_images_does_not_change_results(
    external_folder_blue, tmp_path):

    config = {
        "generate_fruit_mask_params": {
            "background_color": "blue"},
        "calibration_params": {
            "skip_yolo": True},
        }

    batch = BatchAnalyzer(
        path=external_folder_blue,
        analyzer_cls=FruitExternalAnalyzer)

    with_images = tmp_path / "with_images"
    without_images = tmp_path / "without_images"

    batch.run(
        config=config,
        output_path=with_images,
        save_images=True,
        verbose=False)

    results_a = batch.tables.copy()

    assert not batch.errors

    batch.run(
        config=config,
        output_path=without_images,
        save_images=False,
        verbose=False)
    results_b = batch.tables.copy()
    assert not batch.errors

    for name in ("morphology_results", "color_results"):
        assert_frame_equal(results_a[name], results_b[name], check_exact=True)

    assert list(with_images.glob("*_processed.jpg"))
    assert not list(without_images.glob("*_processed.jpg"))

def test_external_parameter_sections():
    params = ExternalFruitAnalyzerParameters()
    config = params.to_dict()

    assert "enhance_locule_contrast_params" not in config
    assert "generate_locule_mask_params" not in config

class DummyPNGAnalyzer(DummyAnalyzer):
    def process_batch_image(self, *, config, annotate=True):
        result = super().process_batch_image(config=config, annotate=annotate)
        result.image_filename = "custom_output.png"
        return result

def test_custom_image_filename(tmp_path):
    input_dir = tmp_path / "images"
    input_dir.mkdir()

    img = np.full((50, 50, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(input_dir / "img1.png"), img)

    batch = BatchAnalyzer(path=input_dir, analyzer_cls=DummyPNGAnalyzer)
    batch.run(num_cores=1, save_images=True, verbose=False)

    results_dir = input_dir / "Results"
    output_img = results_dir / "custom_output.png"

    assert not batch.errors
    assert batch.saved_images == 1
    assert output_img.exists()
    assert not (results_dir / "img1_processed.jpg").exists()

    np.testing.assert_array_equal(cv2.imread(str(output_img)), img)
