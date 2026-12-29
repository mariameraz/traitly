# traitly/utils/batch.py
from typing import Optional, Tuple, List, Dict
from datetime import datetime
import json
from pathlib import Path

import os
import multiprocessing as mp

from ..utils.constants import valid_extensions
from ..utils.validation import _validate_path_exists
from ..utils.environment import get_system_metadata, get_session_metadata

def _get_mp_context():
    """Returns 'spawn' if CUDA is available, otherwise None (default:fork)."""
    try:
        import torch
        if torch.cuda.is_available():
            return mp.get_context('spawn')
    except ImportError:
        pass
    return None

def _validate_num_workers(
    num_workers: Optional[int] = None):
    max_workers = mp.cpu_count()

    if num_workers <= 0:
        num_workers_message = f"    > num_workers: {num_workers} must be at least 1. Using num_workers=1 instead."
        num_workers = 1
    elif num_workers > max_workers:
        num_workers_message = f"    > num_workers: {num_workers} exceeds system cores ({max_workers}). Using {max_workers} instead."
        num_workers = max_workers
    else:
        num_workers_message = None

    return num_workers, num_workers_message


def _valid_images_in_folder(folder_path: str):
    img_paths = sorted(
        [os.path.join(folder_path, f) for f in os.listdir(folder_path)
            if Path(f).suffix.lower() in valid_extensions])

    if not img_paths:
        raise ValueError(
            f"No valid images found in: {folder_path}. "
            "Valid image extensions include: {valid_extensions}")

    return img_paths

def _setup_batch(
    is_directory: bool,
    input_path: str,
    output_path: Optional[str],
    num_workers: int) -> Tuple[str, str, int, Optional[str], List[str]]:

    if not is_directory:
        raise ValueError("analyze_folder() requires a directory path, not a single file.")

    folder_path = input_path
    _validate_path_exists(folder_path, makedir = False)

    num_workers, num_workers_message = _validate_num_workers(num_workers=num_workers)

    if output_path is None:
        results_path = os.path.join(folder_path, "Results")
        output_path = _validate_path_exists(results_path, makedir=True, base_name="")
    else:
        output_path = _validate_path_exists(output_path, makedir=True, base_name="")

    img_paths = _valid_images_in_folder(folder_path)

    return folder_path, output_path, num_workers, num_workers_message, img_paths

def _print_batch_header(
    folder_path: str,
    img_paths: List[str],
    num_workers: int,
    num_workers_message: Optional[str],
    verbose: bool,
    json_path: Optional[str] = None,
    extra_lines: Optional[List[str]] = None):
    if not verbose:
        return
    print("=" * 60)
    print(" Traitly running ⋆✧｡٩(ˊᗜˋ)و✧*｡")
    print("=" * 60)
    print(f"    > Input folder: {folder_path}")
    print(f"    > Image(s) detected: {len(img_paths)}")
    print(num_workers_message if num_workers_message else f"    > num_workers: {num_workers}")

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
    num_workers: int,
    json_path: Optional[str],
    extra_session_lines: Optional[List[str]] = None,
    extra_batch_lines: Optional[List[str]] = None,) -> Tuple[List[str], str, float]:

    session_end = datetime.now()
    total_time = (session_end - session_start).total_seconds()
    avg_time = total_time / len(img_paths) if img_paths else 0
    time_str = f"{total_time:.1f}s" if total_time < 60 else f"{total_time / 60:.1f}min"
    json_report = os.path.abspath(json_path) if json_path else "No JSON file provided"

    lines = [
        "=" * 70,
        "SESSION REPORT",
        "=" * 70,
        *get_session_metadata(session_start=session_start),
        "",
        f"image folder         : {folder_path}",
        f"results folder       : {output_path}",
        f"images found         : {len(img_paths)}",
        f"images ok            : {len(img_paths) - len(errors)}",
        f"images failed        : {len(errors)}",
        f"total time           : {time_str}",
        f"avg per image        : {avg_time:.1f}s"]

    if extra_session_lines:
        lines.extend(extra_session_lines)

    lines += [
        "", "=" * 70, "BATCH PARAMETERS", "=" * 70,
        f"config               : {json_report}",
        f"num_workers            : {num_workers}"]

    if extra_batch_lines:
        lines.extend(extra_batch_lines)

    lines += [
        "", "=" * 70, "SYSTEM INFORMATION", "=" * 70,
        *get_system_metadata()]

    return lines, time_str, avg_time

def _build_error_report(
    errors: List[Dict],
    img_paths: List[str],
    output_path: str,
    session_start: datetime,
    folder_path: str) -> Optional[str]:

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

    return error_txt


def _config_from_json(
    json_path: str,
    config: Dict):
    if json_path is not None and os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            config.update(json.load(f) or {})
