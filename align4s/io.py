"""Image loading and saving utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np

PathLike = Union[str, Path]


def load_image(path: PathLike) -> np.ndarray:
    file_path = Path(path)
    data = np.fromfile(str(file_path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to load image: {file_path}")
    return image


def save_image(path: PathLike, image: np.ndarray) -> Path:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    extension = suffix if suffix in {".png", ".jpg", ".jpeg"} else ".png"
    if suffix != extension:
        file_path = file_path.with_suffix(extension)

    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise ValueError(f"Failed to encode image for saving: {file_path}")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(file_path))
    return file_path
