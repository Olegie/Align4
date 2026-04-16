"""Geometry helpers for 4-point alignment."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


def validate_points(points: Sequence[Point]) -> np.ndarray:
    if len(points) != 4:
        raise ValueError("Exactly 4 points are required.")

    array = np.asarray(points, dtype=np.float32)
    if array.shape != (4, 2):
        raise ValueError("Points must be provided as 4 (x, y) pairs.")
    return array


def order_points(points: Sequence[Point]) -> np.ndarray:
    pts = validate_points(points)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(sums)]  # top-left
    ordered[2] = pts[np.argmax(sums)]  # bottom-right
    ordered[1] = pts[np.argmin(diffs)]  # top-right
    ordered[3] = pts[np.argmax(diffs)]  # bottom-left
    return ordered


def quadrilateral_area(points: Sequence[Point]) -> float:
    pts = order_points(points)
    x = pts[:, 0]
    y = pts[:, 1]
    shifted_x = np.roll(x, -1)
    shifted_y = np.roll(y, -1)
    return abs(float(np.dot(x, shifted_y) - np.dot(y, shifted_x))) * 0.5


def ensure_valid_quadrilateral(points: Sequence[Point], min_area: float = 25.0) -> np.ndarray:
    ordered = order_points(points)
    if quadrilateral_area(ordered) < min_area:
        raise ValueError("Selected points form an area that is too small.")
    return ordered


def default_points(width: int, height: int, inset_ratio: float = 0.08) -> List[Point]:
    inset_x = max(12.0, width * inset_ratio)
    inset_y = max(12.0, height * inset_ratio)
    return [
        (inset_x, inset_y),
        (width - inset_x, inset_y),
        (width - inset_x, height - inset_y),
        (inset_x, height - inset_y),
    ]


def clamp_point(point: Point, width: int, height: int, margin: float = 0.0) -> Point:
    x, y = point
    return (
        max(-margin, min(float(width - 1 + margin), float(x))),
        max(-margin, min(float(height - 1 + margin), float(y))),
    )


def clamp_points(points: Iterable[Point], width: int, height: int, margin: float = 0.0) -> List[Point]:
    return [clamp_point(point, width, height, margin=margin) for point in points]
