"""Resolve the lab model library without mounting it into the project."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

def library(root):
    root = Path(root)
    if root.resolve() != PROJECT:
        return root / "models"
    location = os.getenv("WIZZA_MODELS")
    pointer = PROJECT / "models-path.txt"
    if not location and pointer.is_file():
        location = pointer.read_text(encoding="utf-8-sig").strip()
    return Path(location).expanduser().resolve() if location else root / "models"

def draft_file(name):
    local = PROJECT / "bin" / name
    return local if local.is_file() else library(PROJECT).parent / "bin" / name
