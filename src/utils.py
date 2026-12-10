"""Shared utilities: seeding, config loading, logging, I/O, and metrics helpers."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import yaml
from PIL import Image


def setup_logger(name: str = "alzheimers_triage", level: int = logging.INFO) -> logging.Logger:
    """Create or return a formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML experiment configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    """Write JSON data to disk, creating parent directories if needed."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    """Load JSON data from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(records: Iterable[Dict[str, Any]], path: str | Path) -> None:
    """Write an iterable of dictionaries as JSON Lines."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_jsonl(record: Dict[str, Any], path: str | Path) -> None:
    """Append a single dictionary record to a JSONL file."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read a JSON Lines file into a list of dictionaries."""
    p = Path(path)
    if not p.exists():
        return []
    records: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def resolve_class_label(
    raw_label: Any,
    classes: Sequence[str],
    aliases: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Map raw folder name or CDR score to one of the canonical class names."""
    if raw_label is None:
        return None
    key = str(raw_label).strip()
    if key in classes:
        return key
    if aliases and key in aliases:
        mapped = aliases[key]
        if mapped in classes:
            return mapped
    lowered = key.lower().replace("_", "").replace("-", "").replace(" ", "")
    for cls in classes:
        if cls.lower().replace("_", "").replace("-", "").replace(" ", "") == lowered:
            return cls
    if aliases:
        for alias_k, alias_v in aliases.items():
            if alias_k.lower().replace("_", "").replace("-", "").replace(" ", "") == lowered and alias_v in classes:
                return alias_v
    return None


def minmax_normalize_uint8(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize an image array to [0, 1] and convert to uint8 [0, 255]."""
    arr_f = arr.astype(np.float32)
    min_val = float(np.min(arr_f))
    max_val = float(np.max(arr_f))
    if max_val - min_val > 1e-8:
        norm = (arr_f - min_val) / (max_val - min_val)
    else:
        norm = np.zeros_like(arr_f, dtype=np.float32)
    return np.clip(np.round(norm * 255.0), 0, 255).astype(np.uint8)


def load_rgb_image(image_path: str | Path, image_size: Sequence[int] = (224, 224)) -> Image.Image:
    """Load an image as resized 3-channel RGB PIL Image."""
    img = Image.open(image_path).convert("RGB")
    target_w, target_h = int(image_size[1]), int(image_size[0])
    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    return img


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Compute Macro-F1 without external dependencies."""
    f1_scores: List[float] = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1_scores))
