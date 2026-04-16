"""Fast and conservative rectangular frame detection using OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ..geometry import clamp_points, default_points, ensure_valid_quadrilateral


@dataclass(frozen=True)
class DetectionResult:
    points: np.ndarray
    confidence: float
    used_fallback: bool


def _resize_for_detection(image: np.ndarray, max_side: int = 1600) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, float(max_side) / max(height, width))
    if scale >= 1.0:
        return image, 1.0
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _generate_binary_masks(gray: np.ndarray) -> list[np.ndarray]:
    # Bilateral filter for noise reduction while preserving edges
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Increase contrast before edge detection
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_enhanced = clahe.apply(filtered)
    
    blurred = cv2.GaussianBlur(gray_enhanced, (5, 5), 0)

    # Standard Canny with lower thresholds to catch faint outer edges
    edges = cv2.Canny(blurred, 30, 100)

    # Adaptive Thresholding - very robust for document/frame edges
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        2,
    )

    # Otsu's thresholding
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological gradient to highlight boundaries
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    gradient = cv2.morphologyEx(blurred, cv2.MORPH_GRADIENT, kernel)
    gradient_edges = cv2.Canny(gradient, 20, 80)

    return [edges, adaptive, otsu, gradient_edges]


def _refine_corners(quad: np.ndarray, gray: np.ndarray, edge_map: np.ndarray) -> np.ndarray:
    """Local search to snap corners to the best edge intersections."""
    height, width = gray.shape[:2]
    refined_quad = quad.copy()
    
    # Search radius in pixels
    search_dist = 8
    
    for i in range(4):
        best_pt = refined_quad[i]
        best_local_score = -1.0
        
        orig_x, orig_y = int(refined_quad[i][0]), int(refined_quad[i][1])
        
        # Test a small grid around the current corner
        for dy in range(-search_dist, search_dist + 1):
            for dx in range(-search_dist, search_dist + 1):
                nx, ny = orig_x + dx, orig_y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    # Score based on local edge intensity and contrast
                    # We use a very local score here
                    local_edge = float(edge_map[ny, nx]) / 255.0
                    
                    # Also consider a small window around the point
                    y1, y2 = max(0, ny-2), min(height, ny+3)
                    x1, x2 = max(0, nx-2), min(width, nx+3)
                    window_edge = float(edge_map[y1:y2, x1:x2].mean()) / 255.0
                    
                    score = local_edge * 0.7 + window_edge * 0.3
                    if score > best_local_score:
                        best_local_score = score
                        best_pt = np.array([nx, ny], dtype=np.float32)
        
        refined_quad[i] = best_pt
        
    return refined_quad


def _extract_candidates(masks: list[np.ndarray], min_area: float) -> list[np.ndarray]:
    kernel = np.ones((5, 5), np.uint8)
    candidates: list[np.ndarray] = []

    for mask in masks:
        if mask.dtype != np.uint8:
            continue

        # Clean up the mask
        processed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel, iterations=1)

        # Use both RETR_EXTERNAL (for outer frame) and RETR_LIST (for inner parts)
        for mode in [cv2.RETR_EXTERNAL, cv2.RETR_LIST]:
            contours, _ = cv2.findContours(processed, mode, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < min_area:
                    continue

                perimeter = cv2.arcLength(contour, True)

                # Try different approximation precisions
                for eps in [0.01, 0.02, 0.04]:
                    approx = cv2.approxPolyDP(contour, eps * perimeter, True)

                    # If we found a convex quadrilateral
                    if len(approx) == 4 and cv2.isContourConvex(approx):
                        quad = approx.reshape(4, 2).astype(np.float32)
                        try:
                            candidates.append(ensure_valid_quadrilateral(quad, min_area=min_area))
                            break # Found a good one for this eps
                        except ValueError:
                            continue

                # If approx failed to find a 4-point poly, fallback to minAreaRect
                # but only if we don't have many candidates yet
                if len(candidates) < 10:
                    rect = cv2.minAreaRect(contour)
                    quad = cv2.boxPoints(rect).astype(np.float32)
                    try:
                        candidates.append(ensure_valid_quadrilateral(quad, min_area=min_area))
                    except ValueError:
                        pass

    # Remove duplicates (roughly)
    unique_candidates = []
    for cand in candidates:
        is_duplicate = False
        for existing in unique_candidates:
            if np.allclose(cand, existing, atol=10):
                is_duplicate = True
                break
        if not is_duplicate:
            unique_candidates.append(cand)

    return unique_candidates


def _sample_line(image: np.ndarray, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    length = int(max(abs(float(end[0] - start[0])), abs(float(end[1] - start[1])), 2))
    xs = np.clip(np.linspace(start[0], end[0], length).round().astype(int), 0, width - 1)
    ys = np.clip(np.linspace(start[1], end[1], length).round().astype(int), 0, height - 1)
    return xs, ys


def _candidate_score(quad: np.ndarray, gray: np.ndarray, edge_map: np.ndarray) -> float:
    height, width = gray.shape[:2]

    # Pre-process edge_map for scoring to handle textured frames (like gold patterns)
    # A bit of dilation/closing helps connect the dots on a textured frame edge.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    scored_edges = cv2.dilate(edge_map, kernel, iterations=1)

    image_area = float(width * height)
    area = abs(float(cv2.contourArea(quad.astype(np.float32))))
    if area <= 0:
        return -1.0

    area_ratio = area / image_area
    # Frame detection usually shouldn't take almost the whole image or be tiny
    if area_ratio > 0.95 or area_ratio < 0.05:
        return -1.0

    center = quad.mean(axis=0)
    image_center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    center_distance = float(np.linalg.norm(center - image_center))
    max_center_distance = max(1.0, float(np.linalg.norm(image_center)))
    center_score = 1.0 - min(1.0, center_distance / max_center_distance)

    border_distances = np.stack(
        [
            quad[:, 0],
            quad[:, 1],
            (width - 1) - quad[:, 0],
            (height - 1) - quad[:, 1],
        ],
        axis=1,
    ).min(axis=1)
    margin = max(4.0, min(width, height) * 0.01)
    # Penalty for being too close to the edge
    if int(np.sum(border_distances <= margin)) >= 2:
        border_score = 0.0
    else:
        border_score = float(np.clip(border_distances.mean() / max(margin * 4.0, 1.0), 0.0, 1.0))

    edge_strengths = []
    contrast_strengths = []
    for index in range(4):
        start = quad[index]
        end = quad[(index + 1) % 4]
        xs, ys = _sample_line(scored_edges, start, end)
        edge_strengths.append(float(scored_edges[ys, xs].mean()) / 255.0)

        side = end - start
        side_norm = np.linalg.norm(side)
        if side_norm < 1e-6:
            continue
        normal = np.array([-side[1], side[0]], dtype=np.float32) / side_norm
        midpoint = (start + end) * 0.5
        if np.dot(normal, quad.mean(axis=0) - midpoint) > 0:
            normal *= -1.0

        # Sample contrast over a slightly larger range (e.g. 3, 7, 12 pixels)
        side_contrast = 0.0
        for dist in [4, 8, 14]:
            inner_x = np.clip(np.round(xs + normal[0] * dist).astype(int), 0, width - 1)
            inner_y = np.clip(np.round(ys + normal[1] * dist).astype(int), 0, height - 1)
            outer_x = np.clip(np.round(xs - normal[0] * dist).astype(int), 0, width - 1)
            outer_y = np.clip(np.round(ys - normal[1] * dist).astype(int), 0, height - 1)
            inner_mean = gray[inner_y, inner_x].astype(np.float32).mean()
            outer_mean = gray[outer_y, outer_x].astype(np.float32).mean()
            side_contrast += abs(float(inner_mean - outer_mean)) / 255.0
        contrast_strengths.append(side_contrast / 3.0)

    edge_score = sum(edge_strengths) / max(1, len(edge_strengths))
    contrast_score = sum(contrast_strengths) / max(1, len(contrast_strengths))

    # Prefer larger quadrilaterals (outer frames) over smaller ones (inner canvas).
    # We use a square root to make it less aggressive but still significant.
    # We also cap it to avoid preferring something that's just the whole image.
    area_score = float(np.sqrt(area_ratio) * 2.5)

    # Final weighted score
    return (area_score +
            center_score * 1.2 +
            border_score * 1.0 +
            edge_score * 3.5 +
            contrast_score * 3.0)


def detect_frame(image: np.ndarray) -> DetectionResult:
    if image is None or image.size == 0:
        raise ValueError("Image is empty.")

    original_height, original_width = image.shape[:2]
    working, scale = _resize_for_detection(image)
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    masks = _generate_binary_masks(gray)
    min_area = max(2500.0, working.shape[0] * working.shape[1] * 0.04) # Slightly lower min area
    candidates = _extract_candidates(masks, min_area=min_area)

    # edge_map is the first mask (Canny)
    edge_map = masks[0]
    best_score = -1.0
    best_quad: Optional[np.ndarray] = None
    for candidate in candidates:
        score = _candidate_score(candidate, gray, edge_map)
        if score > best_score:
            best_score = score
            best_quad = candidate

    # Adjusted confidence normalization: max score is now around 8.8
    # We'll use 5.5 as a reasonable divisor for high confidence
    confidence = float(np.clip(best_score / 5.5, 0.0, 1.0))
    if best_quad is None or confidence < 0.45: # Slightly lower threshold for confidence
        fallback = np.asarray(default_points(original_width, original_height), dtype=np.float32)
        fallback = np.asarray(clamp_points(fallback, original_width, original_height), dtype=np.float32)
        return DetectionResult(points=fallback, confidence=confidence, used_fallback=True)

    # Local refinement of corners before scaling back
    best_quad = _refine_corners(best_quad, gray, edge_map)

    if scale != 1.0:
        best_quad = best_quad / scale
    best_quad = np.asarray(clamp_points(best_quad, original_width, original_height), dtype=np.float32)
    return DetectionResult(points=best_quad, confidence=confidence, used_fallback=False)


def detect_frame_corners(image: np.ndarray) -> np.ndarray:
    return detect_frame(image).points
