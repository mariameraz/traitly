# tests/fruit_phenotyping/test_internal_analysis.py

# ============================================================================
# STANDARD LIBRARY
# ============================================================================
from pathlib import Path
import os
# ============================================================================
# THIRD-PARTY
# ============================================================================
import pytest
from unittest.mock import patch
import numpy as np
import cv2

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")  # headless backend, no windows popping up during tests

# ============================================================================
# INTERNAL
# ============================================================================
from traitly.fruit_phenotyping import FruitInternalAnalyzer
import traitly.fruit_phenotyping.internal_analysis as internal_analysis_mod
from traitly.fruit_phenotyping.internal_analysis import _process_internal_image_worker
import traitly.fruit_phenotyping._analyzer.base as base_mod
from traitly.fruit_phenotyping._analyzer.label import LabelInfo
from traitly.fruit_phenotyping._analyzer.scale import ScaleInfo
import traitly.fruit_phenotyping._analyzer.base as base_mod

##########################################################################
# Valid cranberry image
##########################################################################

valid_img = Path(__file__).parent.parent / "data" / "internal" / "img_test_1.jpg"

@pytest.fixture
def cranberry_valid():
    cranberry = FruitInternalAnalyzer(path=valid_img)
    cranberry.load_image(plot=False)
    cranberry.setup_measurements()
    cranberry.generate_fruit_mask(plot=False)
    cranberry.detect_fruits(plot=False)
    cranberry.analyze_morphology(plot=False, display_table=False)
    cranberry.analyze_color(plot=False, display_table=False, tissue="OUTER_PERICARP", color_space="rgb")
    cranberry.results.save_csv()
    cranberry.save_parameters()
    return cranberry


def test_load_image():
    cranberry = FruitInternalAnalyzer(path=valid_img)
    cranberry.load_image(plot=False)
    assert cranberry.workspace.img is not None


def test_morphology_columns(cranberry_valid):
    df = cranberry_valid.results.morphology_results
    assert "fruit_area_cm2" in df.columns
    assert "fruit_circularity" in df.columns
    assert len(df) == 25


def test_circularity_valid_ranges(cranberry_valid):
    df = cranberry_valid.results.morphology_results
    assert df["fruit_circularity"].between(0, 1).all()


def test_skip_yolo():
    cranberry = FruitInternalAnalyzer(path=valid_img)
    cranberry.load_image(plot=False)
    cranberry.setup_measurements(skip_yolo=True)
    cranberry.generate_fruit_mask(plot=False)
    cranberry.detect_fruits(plot=False)
    cranberry.analyze_morphology(plot=False, display_table=False)
    df = cranberry.results.morphology_results
    assert "fruit_area_px2" in df.columns
    assert "fruit_perimeter_px" in df.columns

def test_morphology_cumulative_internal_areas_equal_fruit_area(cranberry_valid):
    df = cranberry_valid.results.morphology_results

    cum_area = (
        df["outer_pericarp_area_cm2"]
        + df["internal_flesh_area_cm2"]
        + df["locules_total_area_cm2"] )
    fruit_area = df["fruit_area_cm2"]
    diff = (fruit_area - cum_area).abs()

    failing = diff[diff > 1e-3] # to mitigate round effect
    if not failing.empty:
        report = df.loc[failing.index, [
            "fruit_area_cm2",
            "outer_pericarp_area_cm2",
            "internal_flesh_area_cm2",
            "locules_total_area_cm2",
        ]].copy()
        report["sum_of_tissues"] = cum_area.loc[failing.index]
        report["abs_diff"] = failing
        pytest.fail(f"{len(failing)} fruit(s) exceed 1e-3 cm^2:\n{report.to_string()}")

##########################################################################
# Invalid image path
##########################################################################

invalid_path = Path(__file__).parent.parent / "data" / "internal" / "img_test_5.jpg"


def test_invalid_path():
    with pytest.raises((FileNotFoundError, ValueError)):
        cranberry = FruitInternalAnalyzer(path=invalid_path)
        cranberry.load_image(plot=False)


##########################################################################
# Slices with not empty locules
##########################################################################

invalid_img = Path(__file__).parent.parent / "data" / "internal" / "img_test_4.jpg"

def test_invalid_locule_segmentation():
    cranberry = FruitInternalAnalyzer(path=invalid_img)
    cranberry.load_image(plot=False)
    cranberry.setup_measurements(skip_yolo=True)
    cranberry.generate_fruit_mask(plot=False)
    cranberry.detect_fruits(plot=False)
    assert len(cranberry.workspace.fruit_locule_map.items()) == 0

def test_fruits_detected(cranberry_valid):
    assert len(cranberry_valid.workspace.fruit_locule_map) > 0

def test_color_columns(cranberry_valid):
    df = cranberry_valid.results.color_results
    assert df is not None
    assert len(df) > 0


def test_axis_orientation(cranberry_valid):
    """Major axis/length should always be greater than minor axis/width"""
    df = cranberry_valid.results.morphology_results

    required_cols = [
        "fruit_major_axis_cm",
        "fruit_minor_axis_cm",
        "fruit_box_length_cm",
        "fruit_box_width_cm"
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"

    assert (df["fruit_major_axis_cm"] >= df["fruit_minor_axis_cm"]).all(), \
        "Found rows where major_axis < minor_axis"

    assert (df["fruit_box_length_cm"] >= df["fruit_box_width_cm"]).all(), \
        "Found rows where box_length < box_width"


def test_no_negative_std(cranberry_valid):
    """Standard deviation columns must be postive"""
    df = cranberry_valid.results.morphology_results

    std_cols = [
        "outer_pericarp_std_thickness_cm",
        "locules_std_area_cm2",
        "locules_std_circularity",
    ]

    for col in std_cols:
        assert col in df.columns, f"Missing column: {col}"
        bad = df[df[col] < 0][col]
        assert bad.empty, (
            f"Column '{col}' has {len(bad)} negative std value(s):\n{bad.to_string()}"
        )

def test_no_negative_measurements(cranberry_valid):
    """All pixel and cm measurements must be positive"""
    df = cranberry_valid.results.morphology_results

    measurement_cols = [col for col in df.columns
                        if col.endswith("_cm")
                        or col.endswith("_cm2")
                        or col.endswith("_px")
                        or col.endswith("_px2")]

    assert measurement_cols, "No measurement columns found"

    for col in measurement_cols:
        bad = df[df[col] < 0][col]
        assert bad.empty, (
            f"Column '{col}' has {len(bad)} negative value(s):\n{bad.to_string()}"
        )

class TestSetupCalibration:

    def test_setup_measurements_raises_without_image(self):
        c = FruitInternalAnalyzer(path=valid_img)
        with pytest.raises(ValueError):
            c.setup_measurements()

    def test_setup_measurements_plot_true(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.setup_measurements(plot=True)


class TestGenerateFruitMaskExtra:
    def test_raises_without_image(self):
        c = FruitInternalAnalyzer(path=valid_img)
        with pytest.raises(ValueError):
            c.generate_fruit_mask(plot=False)

    def test_stamp_mode(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.generate_fruit_mask(plot=False, stamp=True)
        assert c.workspace.mask_fruit is not None

    def test_erosion_px_applied(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.generate_fruit_mask(plot=False)
        no_erosion = c.workspace.mask_fruit.copy()
        c.generate_fruit_mask(plot=False, erosion_px=3)
        assert c.workspace.mask_fruit.sum() <= no_erosion.sum()

    def test_plot_true(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        with patch("matplotlib.pyplot.show"):
            c.generate_fruit_mask(plot=True)

    def test_remove_roi_with_checker_coords(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c._checker_coords = {"x1": 5, "y1": 5, "x2": 30, "y2": 30}
        c.generate_fruit_mask(plot=False, remove_roi=True)
        assert c.workspace.mask_fruit is not None


class TestGenerateLoculeMaskValidation:
    def test_raises_without_fruit_mask(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        with pytest.raises(ValueError):
            c.generate_locule_mask(plot=False)

    def test_raises_without_l_transformed(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.generate_fruit_mask(plot=False)
        with pytest.raises(ValueError):
            c.generate_locule_mask(plot=False)


class TestGenerateLChannelHistogramMethod:

    def test_raises_without_fruit_mask(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        with pytest.raises(ValueError):
            c.generate_l_channel_histogram()

    def test_raises_without_l_transformed(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.generate_fruit_mask(plot=False)
        with pytest.raises(ValueError):
            c.generate_l_channel_histogram()


class TestEditMask:
    def test_raises_without_any_mask(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        with pytest.raises(ValueError):
            c.edit_mask(verbose=False)

    def test_edits_fruit_mask(self, monkeypatch):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.generate_fruit_mask(plot=False)
        fake = c.workspace.mask_fruit.copy()
        monkeypatch.setattr(internal_analysis_mod, "interactive_mask_editor",
                             lambda mask_in, original_img, verbose: fake)
        c.edit_mask(verbose=False)
        assert c.workspace.mask_fruit is fake

    def test_edits_locule_mask(self, monkeypatch):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.setup_measurements(skip_yolo=True)
        c.generate_fruit_mask(plot=False)
        c.enhance_locule_contrast(plot=False)
        c.generate_locule_mask(plot=False)
        fake = c.workspace.mask_locules.copy()
        monkeypatch.setattr(internal_analysis_mod, "interactive_mask_editor",
                             lambda mask_in, original_img, verbose: fake)
        c.edit_mask(verbose=False)
        assert c.workspace.mask_locules is fake

class TestGenerateColorScatterplot:
    def test_raises_without_image(self):
        c = FruitInternalAnalyzer(path=valid_img)
        with pytest.raises(ValueError):
            c.generate_color_scatterplot()

    def test_raises_invalid_sample_size(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        with pytest.raises(ValueError):
            c.generate_color_scatterplot(sample_size=0)

    def test_runs_successfully(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        with patch("matplotlib.pyplot.show"):
            c.generate_color_scatterplot(sample_size=100)


class TestDetectFruitsPlot:
    def test_plot_true_with_locules(self, cranberry_valid):
        with patch("matplotlib.pyplot.show"):
            cranberry_valid.detect_fruits(plot=True)

class TestColorOnlyPath:
    def _fresh_cranberry(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.setup_measurements(skip_yolo=True)
        c.generate_fruit_mask(plot=False)
        c.detect_fruits(plot=False)
        return c

    def test_results_is_none_before_color(self):
        c = self._fresh_cranberry()
        assert c.results is None

    def test_results_created_after_color_only(self):
        c = self._fresh_cranberry()
        c.analyze_color(plot=False, display_table=False, tissue="OUTER_PERICARP", color_space="rgb")
        assert c.results is not None

    def test_color_image_is_annotated_without_morphology(self):
        c = self._fresh_cranberry()
        c.analyze_color(plot=False, display_table=False, tissue="OUTER_PERICARP", color_space="rgb")
        assert c.results.color_image is not None
        assert not (c.results.color_image == c._img_copy).all()

    def test_color_df_populated_without_morphology(self):
        c = self._fresh_cranberry()
        c.analyze_color(plot=False, display_table=False, tissue="OUTER_PERICARP", color_space="rgb")
        df = c.results.color_results
        assert df is not None
        assert len(df) > 0

    def test_morphology_results_stay_empty_when_only_color_run(self):
        c = self._fresh_cranberry()
        c.analyze_color(plot=False, display_table=False, tissue="OUTER_PERICARP", color_space="rgb")
        assert c.results.morphology_results == []

    def test_save_all_works_with_color_only(self, tmp_path):
        c = self._fresh_cranberry()
        c.analyze_color(plot=False, display_table=False, tissue="OUTER_PERICARP", color_space="rgb")
        c.results.save_all(output_path=tmp_path, base_name="color_only")
        assert (tmp_path / "color_only_color_results.csv").exists()

class TestWorkerException:
    def test_worker_returns_error_tuple_on_bad_path(self):
        result = _process_internal_image_worker(
            img_path="nonexistent_img_999.jpg",
            config={},
            analyze_morphology=True,
            analyze_color=True,
        )
        df_morph, df_color, error_dict, n_fruits, annotated_img, filename, elapsed = result
        assert df_morph is None
        assert df_color is None
        assert error_dict["filename"] == "nonexistent_img_999.jpg"
        assert error_dict["status"].startswith("Error:")
        assert n_fruits == 0
        assert annotated_img is None
        assert filename == "nonexistent_img_999.jpg"
        assert elapsed >= 0

class TestLoadImageNoInputPath:
    def test_raises_when_input_path_none(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.input_path = None
        with pytest.raises(ValueError):
            c.load_image(plot=False)

class TestSetupMeasurementsPlotLandscape:
    def test_plot_landscape_orientation(self, monkeypatch):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.workspace.img = cv2.rotate(c.workspace.img, cv2.ROTATE_90_CLOCKWISE)
        h, w = c.workspace.img.shape[:2]
        if h > w:
            pytest.skip("test image is portrait; landscape branch needs w >= h")
        with patch("matplotlib.pyplot.show"):
            c.setup_measurements(plot=True, width_cm=5, length_cm=7)


class TestGenerateLChannelHistogramSuccess:
    def test_runs_successfully(self, monkeypatch):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.generate_fruit_mask(plot=False)
        c.enhance_locule_contrast(plot=False, contrast_method="none")
        called = {}
        def fake_hist(**kwargs):
            called["ok"] = True
        monkeypatch.setattr(internal_analysis_mod, "generate_l_channel_histogram", fake_hist)
        c.generate_l_channel_histogram(otsu_offset=5)
        assert called.get("ok") is True


class TestGenerateLoculeMaskOtsu:
    def _prepared(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.generate_fruit_mask(plot=False)
        c.enhance_locule_contrast(plot=False, contrast_method="none")
        return c

    def test_use_otsu_true_when_offset_given(self, monkeypatch):
        c = self._prepared()
        captured = {}
        def fake_create_mask_locules(**kwargs):
            captured["use_otsu"] = kwargs.get("use_otsu")
            return c.workspace.mask_fruit.copy()
        monkeypatch.setattr(internal_analysis_mod, "create_mask_locules", fake_create_mask_locules)
        c.generate_locule_mask(plot=False, otsu_offset=10)
        assert captured["use_otsu"] is True

    def test_use_otsu_false_when_offset_none(self, monkeypatch):
        c = self._prepared()
        captured = {}
        def fake_create_mask_locules(**kwargs):
            captured["use_otsu"] = kwargs.get("use_otsu")
            return c.workspace.mask_fruit.copy()
        monkeypatch.setattr(internal_analysis_mod, "create_mask_locules", fake_create_mask_locules)
        c.generate_locule_mask(plot=False, otsu_offset=None)
        assert captured["use_otsu"] is False

class TestDetectFruitsValidationAndZeroCount:
    def test_raises_without_mask(self):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        with pytest.raises(ValueError):
            c.detect_fruits(plot=False)

    def test_n_fruits_detected_zero_when_map_none(self, monkeypatch, capsys):
        c = FruitInternalAnalyzer(path=valid_img)
        c.load_image(plot=False)
        c.generate_fruit_mask(plot=False)
        monkeypatch.setattr(base_mod, "find_fruits", lambda *a, **kw: (None, None))
        c.detect_fruits(plot=False, verbose=True)
        captured = capsys.readouterr()
        assert c.workspace.fruit_locule_map is None
        assert "Detected fruits: 0" in captured.out


def _make_analyzer(monkeypatch, tmp_path):
    """Create an FruitInternalAnalyzer instance"""
    monkeypatch.setattr(
        base_mod, "_validate_path_exists", lambda p: None
    )
    fake_path = tmp_path / "fake.jpg"
    fake_path.touch()
    c = FruitInternalAnalyzer(str(fake_path))
    c.workspace.img = np.zeros((20, 20, 3), dtype=np.uint8)
    c._img_rgb = c.workspace.img.copy()
    c._img_copy = c.workspace.img.copy()
    c._img_hsv = c.workspace.img.copy()
    return c

class TestSetupMeasurementsPlotOrientation:
    def _prep_common(self, monkeypatch, tmp_path):
        c = _make_analyzer(monkeypatch, tmp_path)
        monkeypatch.setattr(
            internal_analysis_mod, "detect_label_info",
            lambda *a, **k: LabelInfo("No detected", None),
        )
        monkeypatch.setattr(
            internal_analysis_mod.plt, "figure", lambda figsize=None: figsize
        )
        monkeypatch.setattr(internal_analysis_mod.plt, "show", lambda: None)
        monkeypatch.setattr(internal_analysis_mod.plt, "imshow", lambda *a, **k: None)
        monkeypatch.setattr(internal_analysis_mod.plt, "axis", lambda *a, **k: None)
        monkeypatch.setattr(internal_analysis_mod.plt, "title", lambda *a, **k: None)
        monkeypatch.setattr(internal_analysis_mod.cv2, "boundingRect", lambda c_: (0, 0, 2, 2))
        monkeypatch.setattr(internal_analysis_mod.cv2, "rectangle", lambda *a, **k: None)
        monkeypatch.setattr(internal_analysis_mod.cv2, "putText", lambda *a, **k: None)
        return c

    def test_landscape_image_uses_single_row_multi_col(self, monkeypatch, tmp_path):
        c = self._prep_common(monkeypatch, tmp_path)
        c.workspace.img = np.zeros((10, 40, 3), dtype=np.uint8)  # width > heigth -> landscape

        def fake_calibrate(img, **kw):
            return ScaleInfo(px_per_cm=None,
                ref_roi=[np.array([[0, 0]]), np.array([[1, 1]])],
                annotated_img=img.copy())

        monkeypatch.setattr(internal_analysis_mod, "calibrate_scale", fake_calibrate)

        figsizes = []
        monkeypatch.setattr(
            internal_analysis_mod.plt,
            "figure",
            lambda figsize=None: figsizes.append(figsize),
        )

        c.setup_measurements(plot=True, plot_size=(5, 5), verbose=False)

        assert figsizes[0] == (5, 5)  # else-branch: figsize=(plot_size[0], plot_size[1])

    def test_portrait_image_uses_multi_row_single_col(self, monkeypatch, tmp_path):
        c = self._prep_common(monkeypatch, tmp_path)
        c.workspace.img = np.zeros((40, 10, 3), dtype=np.uint8)  # portrait

        def fake_calibrate(img, **kw):
            return ScaleInfo(
                px_per_cm=None,
                ref_roi=[np.array([[0, 0]]), np.array([[1, 1]])],
                annotated_img=img.copy(),
            )
        monkeypatch.setattr(internal_analysis_mod, "calibrate_scale", fake_calibrate)

        figsizes = []
        monkeypatch.setattr(
            internal_analysis_mod.plt, "figure",
            lambda figsize=None: figsizes.append(figsize),
        )

        c.setup_measurements(plot=True, plot_size=(5, 5), verbose=False)

        # portrait: figsize=(plot_size[0], plot_size[1] * n) con n=2
        assert figsizes[0] == (5, 10)

class TestDetectFruitsBranches:
    def _prep(self, monkeypatch, tmp_path, fruit_map):
        c = _make_analyzer(monkeypatch, tmp_path)
        c.workspace.mask_fruit = np.ones((10, 10), dtype=np.uint8)

        monkeypatch.setattr(
            base_mod,
            "find_fruits",
            lambda mask, **kwargs: (["contour1"], fruit_map),
        )
        monkeypatch.setattr(internal_analysis_mod.plt, "figure", lambda *a, **k: None)
        monkeypatch.setattr(internal_analysis_mod.plt, "show", lambda: None)
        monkeypatch.setattr(internal_analysis_mod.plt, "imshow", lambda *a, **k: None)
        monkeypatch.setattr(internal_analysis_mod.plt, "axis", lambda *a, **k: None)
        monkeypatch.setattr(internal_analysis_mod.plt, "title", lambda *a, **k: None)
        monkeypatch.setattr(internal_analysis_mod.cv2, "drawContours", lambda *a, **k: None)
        return c

    def test_uses_mask_locules_when_available(self, monkeypatch, tmp_path):
        c = self._prep(monkeypatch, tmp_path, {1: [1]})
        c.workspace.mask_locules = np.full((10, 10), 7, dtype=np.uint8)

        used_masks = []

        def fake_find_fruits(mask, **kwargs):
            used_masks.append(mask)
            return ["contour1"], {1: [1]}

        monkeypatch.setattr(base_mod, "find_fruits", fake_find_fruits)

        c.detect_fruits(verbose=False, plot=False)

        assert used_masks[0] is c.workspace.mask_locules

    def test_uses_mask_fruit_when_locules_none(self, monkeypatch, tmp_path):
        c = self._prep(monkeypatch, tmp_path, {1: [1]})
        c.workspace.mask_locules = None

        used_masks = []

        def fake_find_fruits(mask, **kwargs):
            used_masks.append(mask)
            return ["contour1"], {1: [1]}

        monkeypatch.setattr(base_mod, "find_fruits", fake_find_fruits)

        c.detect_fruits(verbose=False, plot=False)

        assert used_masks[0] is c.workspace.mask_fruit

    def test_plot_true_updates_dilation_factor(self, monkeypatch, tmp_path):
        c = self._prep(monkeypatch, tmp_path, {0: []})
        c.workspace.dilation_factor = None

        c.detect_fruits(verbose=False, plot=True, dilation_factor=2.5)

        assert c.workspace.dilation_factor == 2.5

    def test_plot_true_dilation_factor_none_keeps_previous_value(self, monkeypatch, tmp_path):
        c = self._prep(monkeypatch, tmp_path, {0: []})
        c.workspace.dilation_factor = 1.0

        c.detect_fruits(verbose=False, plot=True, dilation_factor=None)

        assert c.workspace.dilation_factor == 1.0

class TestGenerateSingleFruitMasksValidation:
    def _prep_valid(self, monkeypatch, tmp_path):
        c = _make_analyzer(monkeypatch, tmp_path)
        c.workspace.mask_fruit = np.ones((10, 10), dtype=np.uint8)
        c.workspace.contours = ["contour1"]
        c.workspace.fruit_locule_map = {1: [1]}
        monkeypatch.setattr(internal_analysis_mod, "get_single_fruit_masks", lambda **kwargs: None)
        return c

    def test_raises_when_mask_fruit_is_none(self, monkeypatch, tmp_path):
        c = self._prep_valid(monkeypatch, tmp_path)
        c.workspace.mask_fruit = None
        with pytest.raises(ValueError, match="No mask available"):
            c.generate_single_fruit_masks()

    def test_raises_when_contours_is_none(self, monkeypatch, tmp_path):
        c = self._prep_valid(monkeypatch, tmp_path)
        c.workspace.contours = None
        with pytest.raises(ValueError, match="No contours available"):
            c.generate_single_fruit_masks()

    def test_raises_when_fruit_locule_map_is_none(self, monkeypatch, tmp_path):
        c = self._prep_valid(monkeypatch, tmp_path)
        c.workspace.fruit_locule_map = None
        with pytest.raises(ValueError, match="No fruit-locule mapping available"):
            c.generate_single_fruit_masks()

    def test_raises_when_fruit_locule_map_is_empty(self, monkeypatch, tmp_path):
        c = self._prep_valid(monkeypatch, tmp_path)
        c.workspace.fruit_locule_map = {}
        with pytest.raises(ValueError, match="No fruits detected"):
            c.generate_single_fruit_masks()

    def test_uses_mask_locules_when_available(self, monkeypatch, tmp_path):
        c = self._prep_valid(monkeypatch, tmp_path)
        c.workspace.mask_locules = np.full((10, 10), 9, dtype=np.uint8)

        used_masks = []

        def fake_get_single_fruit_masks(**kwargs):
            used_masks.append(kwargs["mask"])

        monkeypatch.setattr(internal_analysis_mod, "get_single_fruit_masks", fake_get_single_fruit_masks)

        c.generate_single_fruit_masks()

        assert used_masks[0] is c.workspace.mask_locules

    def test_uses_mask_fruit_when_locules_none(self, monkeypatch, tmp_path):
        c = self._prep_valid(monkeypatch, tmp_path)
        c.workspace.mask_locules = None

        used_masks = []

        def fake_get_single_fruit_masks(**kwargs):
            used_masks.append(kwargs["mask"])

        monkeypatch.setattr(internal_analysis_mod, "get_single_fruit_masks", fake_get_single_fruit_masks)

        c.generate_single_fruit_masks()

        assert used_masks[0] is c.workspace.mask_fruit

    def test_dilation_factor_provided_updates_attribute(self, monkeypatch, tmp_path):
        c = self._prep_valid(monkeypatch, tmp_path)
        c.workspace.dilation_factor = None

        c.generate_single_fruit_masks(dilation_factor=3.0)

        assert c.workspace.dilation_factor == 3.0

    def test_dilation_factor_none_keeps_previous_value(self, monkeypatch, tmp_path):
        c = self._prep_valid(monkeypatch, tmp_path)
        c.workspace.dilation_factor = 1.5

        c.generate_single_fruit_masks(dilation_factor=None)

        assert c.workspace.dilation_factor == 1.5

    def test_passes_dilation_factor_through_to_get_single_fruit_masks(self, monkeypatch, tmp_path):
        c = self._prep_valid(monkeypatch, tmp_path)
        c.workspace.dilation_factor = 4.2

        received = {}

        def fake_get_single_fruit_masks(**kwargs):
            received.update(kwargs)

        monkeypatch.setattr(internal_analysis_mod, "get_single_fruit_masks", fake_get_single_fruit_masks)

        c.generate_single_fruit_masks()

        assert received["dilation_factor"] == 4.2
