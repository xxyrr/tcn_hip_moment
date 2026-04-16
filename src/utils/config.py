"""
src/utils/config.py
YAML configuration loader with attribute-style access.

Usage:
    from src.utils.config import load_config
    cfg = load_config("config/config.yaml")
    print(cfg.model.channel_size)  # 50
"""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any


class ConfigDict(dict):
    """Dictionary subclass that supports attribute-style access.

    Nested dictionaries are recursively converted so that
    ``cfg.model.kernel_size`` works naturally.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError:
            raise AttributeError(
                f"Config has no attribute '{name}'. "
                f"Available keys: {list(self.keys())}"
            )
        if isinstance(value, dict) and not isinstance(value, ConfigDict):
            value = ConfigDict(value)
            self[name] = value
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError:
            raise AttributeError(f"Config has no attribute '{name}'")


def load_config(path: str | Path) -> ConfigDict:
    """Load a YAML configuration file and return a ConfigDict.

    Parameters
    ----------
    path : str or Path
        Path to the YAML configuration file.

    Returns
    -------
    ConfigDict
        Parsed configuration with attribute-style access.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return ConfigDict(raw)
