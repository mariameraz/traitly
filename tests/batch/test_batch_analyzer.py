import cv2
import numpy as np
import pandas as pd

from traitly.batch import BatchAnalyzer, ImageAnalysisResult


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
