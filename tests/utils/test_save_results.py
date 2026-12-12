# tests/utils/test_save_results.py
#
import os

import cv2
import numpy as np
import pandas as pd
import pytest

from traitly.utils import save_results as sr

@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(20, 30, 3), dtype=np.uint8)

# _ensure_dir_exists
class TestEnsureDirExists:
    def test_creates_parent_directory(self, tmp_path):
        target = tmp_path / "a" / "b" / "file.csv"
        result = sr._ensure_dir_exists(str(target))
        assert (tmp_path / "a" / "b").is_dir()
        assert not target.exists() # only creates the folder, not the file
        assert result == str(target)

    def test_returns_absolute_path(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        result = sr._ensure_dir_exists("rel/file.csv")
        assert os.path.isabs(result)
        assert (tmp_path / "rel").is_dir()

    def test_existing_directory_is_ok(self, tmp_path):
        sr._ensure_dir_exists(str(tmp_path / "file.csv"))

    def test_expands_user(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))  # for Windows
        result = sr._ensure_dir_exists("~/sub/file.csv")
        assert result == str(tmp_path / "sub" / "file.csv")
        assert (tmp_path / "sub").is_dir()


# _save_df
class TestSaveDf:
    def test_none_returns_false(self, tmp_path):
        assert sr._save_df(None, str(tmp_path / "x.csv"), "X") is False

    def test_empty_returns_false_and_writes_nothing(self, tmp_path):
        out = tmp_path / "x.csv"
        assert sr._save_df(pd.DataFrame(), str(out), "X") is False
        assert not out.exists()

    def test_saves_and_returns_true(self, tmp_path):
        out = tmp_path / "x.csv"
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        assert sr._save_df(df, str(out), "X", verbose=False) is True
        pd.testing.assert_frame_equal(pd.read_csv(out), df)

    def test_appends_csv_extension(self, tmp_path):
        sr._save_df(pd.DataFrame({"a": [1]}), str(tmp_path / "x"), "X", verbose=False)
        assert (tmp_path / "x.csv").exists()

    def test_extension_check_is_case_insensitive(self, tmp_path):
        sr._save_df(pd.DataFrame({"a": [1]}), str(tmp_path / "x.CSV"), "X", verbose=False)
        assert (tmp_path / "x.CSV").exists()
        assert not (tmp_path / "x.CSV.csv").exists()

    def test_creates_missing_directories(self, tmp_path):
        out = tmp_path / "new" / "dir" / "x.csv"
        sr._save_df(pd.DataFrame({"a": [1]}), str(out), "X", verbose=False)
        assert out.exists()

    def test_no_index_column(self, tmp_path):
        out = tmp_path / "x.csv"
        sr._save_df(pd.DataFrame({"a": [1, 2]}), str(out), "X", verbose=False)
        assert out.read_text().splitlines()[0] == "a"

    def test_nan_written_as_NaN(self, tmp_path):
        out = tmp_path / "x.csv"
        sr._save_df(pd.DataFrame({"a": [1.0, np.nan]}), str(out), "X", verbose=False)
        assert "NaN" in out.read_text()

    def test_custom_separator(self, tmp_path):
        out = tmp_path / "x.csv"
        sr._save_df(pd.DataFrame({"a": [1], "b": [2]}), str(out), "X", sep=";", verbose=False)
        assert out.read_text().splitlines()[0] == "a;b"

    def test_verbose_prints_message(self, tmp_path, capsys):
        sr._save_df(pd.DataFrame({"a": [1]}), str(tmp_path / "x.csv"), "Morphology", verbose=True)
        assert "Morphology CSV saved at" in capsys.readouterr().out

    def test_not_verbose_is_silent(self, tmp_path, capsys):
        sr._save_df(pd.DataFrame({"a": [1]}), str(tmp_path / "x.csv"), "X", verbose=False)
        assert capsys.readouterr().out == ""

# _save_img

class TestSaveImg:
    def test_default_format_is_jpg(self, tmp_path, img):
        sr._save_img(img, "in/photo.jpg", output_path=str(tmp_path), base_name="photo_processed", verbose=False)
        assert (tmp_path / "photo_processed.jpg").exists()

    @pytest.mark.parametrize("fmt", ["png", ".png", "PNG", ".PNG", " png "])
    def test_format_is_normalized(self, tmp_path, img, fmt):
        sr._save_img(img, "in/photo.jpg", output_path=str(tmp_path), format=fmt,
                     base_name="out", verbose=False)
        assert (tmp_path / "out.png").exists()

    def test_png_roundtrip_is_lossless(self, tmp_path, img):
        sr._save_img(img, "in/photo.jpg", output_path=str(tmp_path), format="png",
                     base_name="out", verbose=False)
        loaded = cv2.imread(str(tmp_path / "out.png"))
        np.testing.assert_array_equal(loaded, img)

    def test_jpg_quality_affects_file_size(self, tmp_path, img):
        sr._save_img(img, "p.jpg", output_path=str(tmp_path / "hi"), base_name="a", quality=95, verbose=False)
        sr._save_img(img, "p.jpg", output_path=str(tmp_path / "lo"), base_name="a", quality=10, verbose=False)
        assert (tmp_path / "lo" / "a.jpg").stat().st_size < (tmp_path / "hi" / "a.jpg").stat().st_size

    def test_file_path_as_output_path_raises(self, tmp_path, img):
        with pytest.raises(RuntimeError, match="must be a directory"):
            sr._save_img(img, "p.jpg", output_path=str(tmp_path / "foto.png"), verbose=False)
        assert not (tmp_path / "foto.png").exists()

    def test_custom_name_via_base_name_and_format(self, tmp_path, img):
        sr._save_img(img, path=None, output_path=str(tmp_path),
                     base_name="custom_name", format="png", verbose=False)
        assert (tmp_path / "custom_name.png").exists()

    def test_output_path_none_uses_input_directory(self, tmp_path, img):
        src = tmp_path / "photo.jpg"
        sr._save_img(img, str(src), output_path=None, verbose=False)
        assert (tmp_path / "photo.jpg").exists()

    def test_base_name_derived_from_input_path(self, tmp_path, img):
        sr._save_img(img, "somewhere/fruit_01.jpg", output_path=str(tmp_path), verbose=False)
        assert (tmp_path / "fruit_01.jpg").exists()

    def test_creates_output_directory(self, tmp_path, img):
        out_dir = tmp_path / "does" / "not" / "exist"
        sr._save_img(img, "p.jpg", output_path=str(out_dir), base_name="x", verbose=False)
        assert (out_dir / "x.jpg").exists()

    def test_overwrites_existing_file(self, tmp_path, img):
        sr._save_img(img, "p.jpg", output_path=str(tmp_path), format="png", base_name="x", verbose=False)
        other = np.zeros_like(img)
        sr._save_img(other, "p.jpg", output_path=str(tmp_path), format="png", base_name="x", verbose=False)
        np.testing.assert_array_equal(cv2.imread(str(tmp_path / "x.png")), other)

    def test_unsupported_format_raises_clear_error(self, tmp_path, img):
        with pytest.raises(RuntimeError, match="Unsupported format"):
            sr._save_img(img, "p.jpg", output_path=str(tmp_path), format="pdf",
                         base_name="x", verbose=False)

    def test_no_path_and_no_file_extension_raises(self, tmp_path, img):
        with pytest.raises(RuntimeError, match="No path provided"):
            sr._save_img(img, path=None, output_path=str(tmp_path), verbose=False)

    def test_imwrite_failure_raises(self, tmp_path, img, monkeypatch):
        monkeypatch.setattr(sr.cv2, "imwrite", lambda *a, **k: False)
        with pytest.raises(RuntimeError, match="Could not write image"):
            sr._save_img(img, "p.jpg", output_path=str(tmp_path), base_name="x", verbose=False)

    def test_verbose_prints_path(self, tmp_path, img, capsys):
        sr._save_img(img, "p.jpg", output_path=str(tmp_path), base_name="x", verbose=True)
        assert "Image saved at" in capsys.readouterr().out

    def test_not_verbose_is_silent(self, tmp_path, img, capsys):
        sr._save_img(img, "p.jpg", output_path=str(tmp_path), base_name="x", verbose=False)
        assert capsys.readouterr().out == ""

    def test_unknown_extension_is_treated_as_directory(self, tmp_path, img):
        """Documenta el comportamiento actual: 'out.xyz' no es extensión válida,
        así que se interpreta como carpeta y la imagen queda dentro."""
        sr._save_img(img, "p.jpg", output_path=str(tmp_path / "out.xyz"), base_name="x", verbose=False)
        assert (tmp_path / "out.xyz" / "x.jpg").exists()


# _format_output_path

class TestFormatOutputPath:
    def test_uses_given_base_name_and_output_path(self):
        out, name = sr._format_output_path("in/a.jpg", "mine", "_processed", "out_dir")
        assert (out, name) == ("out_dir", "mine_processed")

    def test_output_path_defaults_to_input_directory(self):
        out, _ = sr._format_output_path(os.path.join("in", "a.jpg"), "mine", "_s")
        assert out == "in"

    def test_base_name_derived_from_input(self, monkeypatch):
        monkeypatch.setattr(sr, "detect_img_name", lambda p: os.path.basename(p))
        _, name = sr._format_output_path("in/fruit_01.jpg", None, "_processed", "out")
        assert name == "fruit_01_processed"

# _to_df
class TestToDf:
    def test_none_gives_empty_df(self):
        assert sr._to_df(None).empty

    def test_dataframe_is_returned_unchanged(self):
        df = pd.DataFrame({"a": [1]})
        assert sr._to_df(df) is df

    def test_list_of_dicts(self):
        df = sr._to_df([{"a": 1}, {"a": 2}])
        assert df["a"].tolist() == [1, 2]

    def test_dict_of_lists(self):
        assert sr._to_df({"a": [1, 2]}).shape == (2, 1)

    def test_invalid_input_gives_empty_df(self):
        assert sr._to_df({"a": 1}).empty

# _save_results
class TestSaveResults:
    @pytest.fixture
    def morph(self):
        return pd.DataFrame({"fruit_id": [1, 2], "fruit_area": [10.0, 12.5]})

    @pytest.fixture
    def color(self):
        return pd.DataFrame({"fruit_id": [1, 2], "L": [50, 60]})

    def test_saves_both_files(self, tmp_path, morph, color):
        base = str(tmp_path / "img")
        sr._save_results(morph, color, base, ",", False)
        assert (tmp_path / "img_morphology_results.csv").exists()
        assert (tmp_path / "img_color_results.csv").exists()

    def test_saves_only_morphology_when_color_empty(self, tmp_path, morph):
        base = str(tmp_path / "img")
        sr._save_results(morph, pd.DataFrame(), base, ",", False)
        assert (tmp_path / "img_morphology_results.csv").exists()
        assert not (tmp_path / "img_color_results.csv").exists()

    def test_nothing_to_save_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No morphology or color"):
            sr._save_results(pd.DataFrame(), pd.DataFrame(), str(tmp_path / "img"), ",", False)

    def test_require_morph_raises_when_empty(self, tmp_path, color):
        with pytest.raises(ValueError, match="morphology"):
            sr._save_results(pd.DataFrame(), color, str(tmp_path / "img"), ",", False, require_morph=True)
        assert not (tmp_path / "img_color_results.csv").exists()

    def test_require_color_raises_when_empty(self, tmp_path, morph):
        with pytest.raises(ValueError, match="color"):
            sr._save_results(morph, pd.DataFrame(), str(tmp_path / "img"), ",", False, require_color=True)

    def test_respects_separator(self, tmp_path, morph):
        sr._save_results(morph, pd.DataFrame(), str(tmp_path / "img"), ";", False)
        header = (tmp_path / "img_morphology_results.csv").read_text().splitlines()[0]
        assert header == "fruit_id;fruit_area"
