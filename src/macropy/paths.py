"""Local economic data paths; importing creates no directories."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("MACROPY_DATA_DIR", REPO_ROOT / "data"))


def get_data_path(*parts: str) -> Path:
    return DATA_DIR.joinpath(*parts)


__all__ = ["REPO_ROOT", "DATA_DIR", "get_data_path"]
