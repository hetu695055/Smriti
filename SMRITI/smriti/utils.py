"""Shared utilities: config loading, seeding, FFmpeg/FFprobe discovery, and label taxonomy."""

from __future__ import annotations

import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_ffmpeg_exe() -> str:
    """Return path to ffmpeg executable (system PATH, winget/local install, or imageio-ffmpeg)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    # Check common Windows winget Gyan.FFmpeg location
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.exists():
            for exe in winget_pkgs.rglob("ffmpeg.exe"):
                return str(exe)
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg not found on PATH, WinGet packages, or imageio-ffmpeg. "
            "Install FFmpeg (e.g. `winget install Gyan.FFmpeg`)."
        ) from exc


def get_ffprobe_exe() -> str | None:
    """Return path to ffprobe executable if available, else None."""
    found = shutil.which("ffprobe")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.exists():
            for exe in winget_pkgs.rglob("ffprobe.exe"):
                return str(exe)
    ffmpeg_path = Path(get_ffmpeg_exe())
    sibling = ffmpeg_path.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if sibling.exists():
        return str(sibling)
    return None


@dataclass(frozen=True)
class LabelInfo:
    id: int
    name: str
    keywords: list[str]
    color: str
    ucf_sources: list[str]


class Taxonomy:
    """Unified SMRITI label taxonomy loaded from configs/labels.yaml."""

    def __init__(self, labels_path: str | Path = "configs/labels.yaml") -> None:
        cfg = load_yaml(labels_path)
        self.classes: list[LabelInfo] = [
            LabelInfo(
                id=int(c["id"]),
                name=str(c["name"]),
                keywords=list(c.get("keywords", [])),
                color=str(c.get("color", "#64748b")),
                ucf_sources=list(c.get("ucf_sources", [])),
            )
            for c in cfg["classes"]
        ]
        self.by_id = {c.id: c for c in self.classes}
        self.by_name = {c.name: c for c in self.classes}
        self.ucf_to_label: dict[str, LabelInfo] = {}
        for c in self.classes:
            for src in c.ucf_sources:
                self.ucf_to_label[src.lower()] = c

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def map_ucf_folder(self, folder_name: str) -> LabelInfo:
        key = folder_name.strip().lower()
        if key in self.ucf_to_label:
            return self.ucf_to_label[key]
        if "normal" in key:
            return self.by_name["normal"]
        raise KeyError(f"Unknown UCF folder name: {folder_name!r}")

    def format_hms(self, seconds: float) -> str:
        s = max(0, int(round(seconds)))
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{sec:02d}"
