# traitly/utils/batch.py
# ============================================================================
# STANDARD LIBRARY
# ============================================================================
import os
import cv2
from typing import Optional, Tuple, List, Callable, Dict
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
import json
import multiprocessing as mp

# ============================================================================
# THIRD-PARTY
# ============================================================================
import pandas as pd
from tqdm import tqdm

# ============================================================================
# INTERNAL
# ============================================================================
from traitly import __version__
from traitly.utils.environment import get_package_versions
from traitly.utils.validation import (
    _validate_path_exists,
    _validate_num_cores,
    _valid_images_in_folder,
)


def _get_mp_context():
    """Returns 'spawn' if CUDA is available, otherwise None (default:fork)."""
    try:
        import torch
        if torch.cuda.is_available():
            return mp.get_context('spawn')
    except ImportError:
        pass
    return None

def _setup_batch(
    is_directory: bool,
    input_path: str,
    output_path: Optional[str],
    num_cores: int,
) -> Tuple[str, str, int, Optional[str], List[str]]:

    if not is_directory:
        raise ValueError(
            "analyze_folder() requires a directory path, not a single file."
        )

    folder_path = input_path
    _validate_path_exists(folder_path, makedir = False)

    num_cores, num_cores_message = _validate_num_cores(num_cores=num_cores)

    if output_path is None:
        results_path = os.path.join(folder_path, "Results")
        output_path = _validate_path_exists(results_path, makedir=True, base_name="")
    else:
        output_path = _validate_path_exists(output_path, makedir=True, base_name="")

    img_paths = _valid_images_in_folder(folder_path)

    return folder_path, output_path, num_cores, num_cores_message, img_paths

def _print_batch_header(
    folder_path: str,
    img_paths: List[str],
    num_cores: int,
    num_cores_message: Optional[str],
    verbose: bool,
    json_path: Optional[str] = None,
    extra_lines: Optional[List[str]] = None,
):
    if not verbose:
        return
    print("=" * 60)
    print(" Traitly running ⋆✧｡٩(ˊᗜˋ)و✧*｡")
    print("=" * 60)
    print(f"    > Input folder: {folder_path}")
    print(f"    > Image(s) detected: {len(img_paths)}")
    print(num_cores_message if num_cores_message else f"    > num_cores: {num_cores}"
    )
    if json_path is not None:
        print(f"    > Parameters loaded from: {os.path.abspath(json_path)}\n")
    if extra_lines:
        for line in extra_lines:
            if line is not None:
                print(line)


def _build_session_lines(
    session_start: datetime,
    folder_path: str,
    output_path: str,
    img_paths: List[str],
    errors: List[Dict],
    num_cores: int,
    json_path: Optional[str],
    extra_lines: Optional[List[str]] = None,
) -> Tuple[List[str], str, str]:
    session_end = datetime.now()
    total_time = (session_end - session_start).total_seconds()
    avg_time = total_time / len(img_paths) if img_paths else 0
    time_str = f"{total_time:.1f}s" if total_time < 60 else f"{total_time / 60:.1f}min"
    json_report = os.path.abspath(json_path) if json_path else "No JSON file provided"

    lines = [
        "=" * 70, "SESSION REPORT", "=" * 70,
        f"traitly              : {__version__}",
        f"run date             : {session_start.strftime('%Y-%m-%d %H:%M:%S')}",
        f"image folder         : {folder_path}",
        f"results folder       : {output_path}",
        f"images found         : {len(img_paths)}",
        f"images ok            : {len(img_paths) - len(errors)}",
        f"images failed        : {len(errors)}",
        f"JSON path            : {json_report}",
        f"num_cores            : {num_cores}",
        f"total time           : {time_str}",
        f"avg per image        : {avg_time:.1f}s",
    ]

    if extra_lines:
        lines += extra_lines

    return lines, time_str, avg_time


def _build_error_report(
    errors: List[Dict],
    img_paths: List[str],
    output_path: str,
    session_start: datetime,
    folder_path: str,
) -> Optional[str]:
    if not errors:
        return None

    col1_w = max(len("IMAGE"), max(len(e["filename"]) for e in errors)) + 2
    col2_w = max(len("ERROR"), max(len(e["status"]) for e in errors)) + 2
    sep = f"+{'-' * col1_w}+{'-' * col2_w}+"
    header = f"| {'IMAGE':<{col1_w - 2}} | {'ERROR':<{col2_w - 2}} |"

    error_lines = [
        "=" * 70, "ERROR REPORT", "=" * 70,
        f"run date   : {session_start.strftime('%Y-%m-%d %H:%M:%S')}",
        f"folder     : {folder_path}",
        f"failed     : {len(errors)}/{len(img_paths)} images",
        "", sep, header, sep,
    ] + [f"| {e['filename']:<{col1_w - 2}} | {e['status']:<{col2_w - 2}} |" for e in errors] + [sep]

    error_txt = os.path.join(output_path, "error_report.txt")
    with open(error_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(error_lines))


def _config_from_json(
    json_path: str,
    config: Dict,
):
    if json_path is not None and os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            config.update(json.load(f) or {})
