"""Utilities for loading and saving JSON and JSONL files."""

import json
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict]:
    """
    Load a JSON Lines file.

    Each line represents an independent JSON object.
    The function returns a list containing all records.
    """

    records = []

    # Open the file in read mode using UTF-8 encoding.
    with open(path, "r", encoding="utf-8") as file:

        # Read the file one line at a time.
        for line in file:

            # Ignore empty lines.
            if line.strip():

                # Convert the JSON string into a Python object.
                records.append(json.loads(line))

    return records


def load_json(path: str | Path) -> Any:
    """
    Load a standard JSON file into a Python object.
    """

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: Any, path: str | Path, *, allow_nan: bool = True) -> None:
    """
    Save a Python object to a JSON file.
    """

    path = Path(path)

    # Create the parent directory if it does not exist.
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:

        # Preserve scientific characters and make the
        # resulting file readable by humans.
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=allow_nan
        )