# traitly/utils/manage_params.py
import os
import copy
import json

from typing import Optional, Dict, Union


def _get_params(params: Dict, section: str) -> Dict:
    return params.get(section, {}) or {}

def _clean_params(d: Dict) -> Dict:
    """Remove None values to avoid overriding defaults."""
    return {k: v for k, v in d.items() if v is not None}


def resolve_config(
    config: Optional[Union[Dict, str, os.PathLike]] = None) -> Dict:
    """Resolve configuration from a dictionary or JSON file."""

    if config is None:
        return {}

    if isinstance(config, dict):
        return copy.deepcopy(config)

    if isinstance(config, (str, os.PathLike)):
        with open(config, "r", encoding="utf-8") as f:
            params = json.load(f)

        if not isinstance(params, dict):
            raise ValueError("The JSON configuration must contain a dictionary.")

        return params

    raise TypeError("config must be a dictionary, a JSON file path, or None.")
