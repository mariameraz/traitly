# traitly/utils/environment.py
# ============================================================================
# STANDARD LIBRARY
# ============================================================================
from typing import Dict, Optional
import importlib.metadata
from packaging.requirements import Requirement
from datetime import datetime
import platform
import psutil

import cv2

try:
    import torch
except ImportError:
    torch = None

try:
    _GPU_AVAILABLE = torch is not None and torch.cuda.is_available()
except Exception:
    _GPU_AVAILABLE = False

def _get_gpu_info() -> str:
    """Return the available GPU backend."""
    if torch is None:
        return "PyTorch not installed"
    if _GPU_AVAILABLE:
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"

    return "none; cpu only"

def get_package_versions(
    package_name: str = "traitly") -> Dict[str, str]:
    # Import all the dependencies required by traitly
    requires = importlib.metadata.requires(package_name) or []
    # Clean the returnt and only keep the package's name
    packages = [Requirement(req).name for req in requires]

    # Check if they are installed and return their version
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not installed"

    return versions

def get_session_metadata(
    img_path: Optional[str] = None, session_start: Optional[datetime] = None) -> list[str]:
    traitly_version = importlib.metadata.version("traitly")
    run_date = session_start if session_start is not None else datetime.now()

    lines = [
        f"traitly: {traitly_version}",
        f"python: {platform.python_version()}",
        f"run date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    if img_path is not None:
        lines.insert(2, f"image: {img_path}")

    return lines


def get_system_metadata() -> list[str]:
    return [
        f"os: {platform.system()} {platform.release()}",
        f"architecture: {platform.machine()}",
        f"cpu cores: {psutil.cpu_count(logical=False)} cores ({psutil.cpu_count(logical=True)} threads)",
        f"ram: {psutil.virtual_memory().total / (1024**3):.1f} GB",
        f"gpu: {_get_gpu_info()}",
        f"opencv ipp enabled: {cv2.ipp.useIPP()}",
        f"opencv ipp version: {cv2.ipp.getIppVersion()}"
    ]
