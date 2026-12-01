"""Consistent human-readable JSON output for experiment tools."""

import json
from pathlib import Path


def write_json(path, value) -> None:
    """Write strict JSON to an existing directory with stable key ordering."""
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
