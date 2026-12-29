# traitly/batch/analyzer.py
#
import copy
import os
import warnings

from datetime import datetime
from collections import defaultdict

import cv2
import pandas as pd
from tqdm import tqdm


from .worker import iter_image_results
from .helpers import _setup_batch, _print_batch_header, _build_session_lines, _build_error_report
from ..utils.environment import get_package_versions
from ..utils.manage_params import resolve_config

class BatchAnalyzer:
    """Process multiple images using a configurable analyzer."""

    def __init__(self, path: str, analyzer_cls):

        self.input_path = os.path.abspath(path)
        self.analyzer_cls = analyzer_cls

        if not callable(analyzer_cls):
            raise TypeError("analyzer_cls must be callable.")

        self.output_path = None

        self.tables = {}
        self.counts = {}
        self.errors = []
        self.per_image_times = []
        self.saved_images = 0

    def run(
        self,
        *,
        config=None,
        analysis_options=None,
        output_path=None,
        num_workers=1,
        save_images=True,
        verbose=True) -> None:
        """Prepare and execute a batch analysis."""

        has_session = isinstance(config, (str, os.PathLike))
        json_path = os.fspath(config) if has_session else None

        config = resolve_config(config)

        analysis_options = copy.deepcopy(analysis_options or {})

        # Allow analyzers to prepare their own configuration.
        prepare_config = getattr(self.analyzer_cls, "prepare_batch_config", None)

        if prepare_config is not None:
            config = prepare_config(config, has_session=has_session)

        self._run_prepared(
                config=config,
                json_path=json_path,
                analysis_options=analysis_options,
                output_path=output_path,
                num_workers=num_workers,
                save_images=save_images,
                verbose=verbose)

    def _run_prepared(
        self,
        *,
        config,
        json_path,
        analysis_options,
        output_path,
        num_workers,
        save_images,
        verbose) -> None:

        (folder_path, self.output_path, num_workers, num_workers_message, img_paths) = _setup_batch(
            is_directory=os.path.isdir(self.input_path),
            input_path=self.input_path,
            output_path=output_path,
            num_workers=num_workers)

        session_start = datetime.now()

        _print_batch_header(
            folder_path=folder_path,
            img_paths=img_paths,
            num_workers=num_workers,
            num_workers_message=num_workers_message,
            verbose=verbose,
            json_path=json_path,
            extra_lines=[
                f"    > Analyzer: {self.analyzer_cls.__name__}",
                f"    > Save annotated images: {save_images}",
            ] + [
                f"    > {key}: {value}"
                for key, value in analysis_options.items()
            ],
        )

        loop_options = dict(
            img_paths=img_paths,
            config=config,
            analysis_options=analysis_options,
            save_images=save_images,
            verbose=verbose)

        try:
            self._collect_results(
                num_workers=num_workers,
                **loop_options)

        except Exception as e:

            mp_errors = ("spawn", "fork", "bootstrapping", "CUDA")

            if num_workers == 1 or not any(
                msg in str(e) for msg in mp_errors):
                raise

            if verbose:
                print("\nMultiprocessing failed. Falling back to single-core processing.")

            num_workers = 1

            self._collect_results(num_workers=num_workers, **loop_options)

        self._save_tables()

        self._save_reports(
            folder_path=folder_path,
            img_paths=img_paths,
            session_start=session_start,
            json_path=json_path,
            config=config,
            analysis_options=analysis_options,
            num_workers=num_workers,
            save_images=save_images)

        if verbose:
            total_images = len(img_paths)
            failed_images = len(self.errors)
            successful_images = total_images - failed_images

            if failed_images == total_images:
                print("\n( ദ്ദി ༎ຶ‿༎ຶ ) Task failed successfully " + "=" * 34)
            else:
                print("\n( ദ്ദി ˙ᗜ˙ ) Finished " + "=" * 39)

            print("    > Image(s) processed:")
            print(f"        - Successfully: {successful_images}/{total_images} img(s)")
            print(f"        - Errors: {failed_images}/{total_images} img(s)")

            for key, count in self.counts.items():
                print(f"        - Total {key}: {count}")

            print("    > Files saved:")
            print(f"        - {self.saved_images} processed image(s)")

            for name in self.tables:
                print(f"        - {name}.csv")

            print("        - session_report.txt")
            print(f"    > Results folder: {self.output_path}")

            if self.errors:
                print("    > For more details, check the error report.")


    def _collect_results(
        self,
        *,
        img_paths,
        config,
        analysis_options,
        save_images,
        num_workers,
        verbose):

        tables = defaultdict(list)
        counts = defaultdict(int)

        self.errors = []
        self.per_image_times = []
        self.saved_images = 0

        iterator = iter_image_results(
            img_paths,
            analyzer_cls=self.analyzer_cls,
            config=config,
            analysis_options=analysis_options,
            save_images=save_images,
            num_workers=num_workers)

        warning_emitted = False

        for filename, elapsed, result in tqdm(
            iterator,
            total=len(img_paths),
            desc="Processing images",
            unit="img",
            disable=not verbose):

            status = "ok"

            if result.error is not None:
                self.errors.append({"filename": filename, "status": result.error})
                status = "error"
            else:
                for name, df in result.tables.items():
                    if df is not None:
                        tables[name].append(df)

                for name, count in result.counts.items():
                    counts[name] += count

                if save_images and result.annotated_image is not None:

                    stem = os.path.splitext(filename)[0]
                    image_filename = (result.image_filename or f"{stem}_processed.jpg")

                    try:
                        if (os.path.basename(image_filename) != image_filename
                            or image_filename in (".", "..")):
                            raise ValueError("Invalid output image filename.")

                        output_img = os.path.join(self.output_path, image_filename)
                        saved = cv2.imwrite(output_img, result.annotated_image)

                        if not saved:
                            raise IOError("Could not save output image.")

                        self.saved_images += 1

                    except Exception as e:
                        self.errors.append({"filename": filename, "status": f"[save_image] {e}"})
                        status = "error"

            self.per_image_times.append({
                "filename": filename,
                "time_s": round(elapsed, 2),
                "status": status,
                **result.counts})

            processed_images = len(self.per_image_times)
            failed_images = len(self.errors)
            failure_rate = failed_images / processed_images

            # When 20 or more images are being processed, if 50% of them have failed, warn user about it
            if (not warning_emitted and processed_images >= 20 and failure_rate >= 0.50):
                warnings.warn(
                    f"{failed_images}/{processed_images} images processed so far "
                    f"have failed ({failure_rate:.1%}). "
                    "Consider reviewing your analysis configuration. "
                    "Batch analysis will continue.",
                    RuntimeWarning)

                warning_emitted = True

        self.tables = {
            name: pd.concat(frames, ignore_index=True)
            for name, frames in tables.items()}

        self.counts = dict(counts)

    def _save_tables(self):
        """Save all result tables."""
        for name, df in self.tables.items():
            if not name or os.path.basename(name) != name:
                raise ValueError(f"Invalid result table name: {name}")

            csv_path = os.path.join(self.output_path, f"{name}.csv")
            df.to_csv(csv_path, index=False)

    def _save_reports(
        self,
        *,
        folder_path,
        img_paths,
        session_start,
        json_path,
        config,
        analysis_options,
        num_workers,
        save_images):

        extra_session_lines = [f"images saved         : {self.saved_images}"]
        extra_session_lines.extend(f"total {name:<15}: {count}" for name, count in self.counts.items())

        extra_batch_lines = [
                f"analyzer             : {self.analyzer_cls.__name__}",
                f"save_images          : {save_images}"]
        extra_batch_lines.extend(f"{key:<21}: {value}" for key, value in analysis_options.items())

        session_lines, _, _ = _build_session_lines(
            session_start=session_start,
            folder_path=folder_path,
            output_path=self.output_path,
            img_paths=img_paths,
            errors=self.errors,
            num_workers=num_workers,
            json_path=json_path,
            extra_session_lines=extra_session_lines,
            extra_batch_lines=extra_batch_lines)

        session_lines += [
            "",
            "=" * 70,
            "ANALYSIS PARAMETERS",
            "=" * 70]

        for section, params in config.items():
            if not isinstance(params, dict) or not params:
                continue

            title = section.removesuffix("_params").upper()
            session_lines.append(f"\n{title}:")
            for key, value in params.items():
                session_lines.append(f"   - {key}: {value}")

        session_lines += [
            "",
            "=" * 70,
            "DEPENDENCIES",
            "=" * 70]

        session_lines.extend(f"   - {pkg:<30} {version}" for pkg, version in get_package_versions().items())
        report_path = os.path.join(self.output_path, "session_report.txt")

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(session_lines))

        _build_error_report(
            errors=self.errors,
            img_paths=img_paths,
            output_path=self.output_path,
            session_start=session_start,
            folder_path=folder_path)
