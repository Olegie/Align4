"""Core perspective alignment logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import cv2
import numpy as np

from .geometry import Point, ensure_valid_quadrilateral


@dataclass
class AlignmentResult:
    image: np.ndarray
    mask: np.ndarray
    ordered_points: np.ndarray
    output_size: Tuple[int, int]


def compute_output_size(ordered_points: Sequence[Point]) -> Tuple[int, int]:
    pts = np.asarray(ordered_points, dtype=np.float32)
    width_top = np.linalg.norm(pts[1] - pts[0])
    width_bottom = np.linalg.norm(pts[2] - pts[3])
    height_right = np.linalg.norm(pts[2] - pts[1])
    height_left = np.linalg.norm(pts[3] - pts[0])

    width = max(1, int(round(max(width_top, width_bottom))))
    height = max(1, int(round(max(height_left, height_right))))

    return width, height


def warp_perspective(image: np.ndarray, points: Sequence[Point]) -> AlignmentResult:
    ordered = ensure_valid_quadrilateral(points)
    width, height = compute_output_size(ordered)

    destination = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(ordered, destination)
    warped = cv2.warpPerspective(image, matrix, (width, height))
    
    # Create a mask of the valid content
    h, w = image.shape[:2]
    image_mask = np.ones((h, w), dtype=np.uint8) * 255
    warped_mask = cv2.warpPerspective(image_mask, matrix, (width, height))
    
    return AlignmentResult(
        image=warped, 
        mask=warped_mask,
        ordered_points=ordered, 
        output_size=(width, height)
    )
