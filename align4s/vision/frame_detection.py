"""Robust rectangular frame detection using OpenCV."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import cv2
import numpy as np

from ..geometry import clamp_points, default_points, ensure_valid_quadrilateral


@dataclass(frozen=True)
class DetectionResult:
    points: np.ndarray
    confidence: float
    used_fallback: bool
    strategy: str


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


def _line_intersection(line_a: np.ndarray, line_b: np.ndarray) -> Optional[np.ndarray]:
    x1, y1, x2, y2 = line_a.astype(np.float32)
    x3, y3, x4, y4 = line_b.astype(np.float32)
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(float(denominator)) < 1e-6:
        return None

    det_a = x1 * y2 - y1 * x2
    det_b = x3 * y4 - y3 * x4
    px = (det_a * (x3 - x4) - (x1 - x2) * det_b) / denominator
    py = (det_a * (y3 - y4) - (y1 - y2) * det_b) / denominator
    return np.array([px, py], dtype=np.float32)


def _normalize_line(line: np.ndarray) -> tuple[float, float]:
    x1, y1, x2, y2 = line.astype(np.float32)
    dx = float(x2 - x1)
    dy = float(y2 - y1)
    angle = abs(float(np.degrees(np.arctan2(dy, dx))))
    angle = min(angle, 180.0 - angle)
    length = float(np.hypot(dx, dy))
    return angle, length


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

    # Sobel magnitude catches long clean borders even when Canny breaks them.
    sobel_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobel_x, sobel_y)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, sobel_mask = cv2.threshold(magnitude, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return [edges, adaptive, otsu, gradient_edges, sobel_mask]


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


def _extract_line_candidates(gray: np.ndarray, edge_map: np.ndarray, min_area: float) -> list[np.ndarray]:
    height, width = gray.shape[:2]
    min_length = max(40, int(round(min(width, height) * 0.25)))
    max_gap = max(12, int(round(min(width, height) * 0.04)))

    line_segments = cv2.HoughLinesP(
        edge_map,
        1,
        np.pi / 180.0,
        threshold=80,
        minLineLength=min_length,
        maxLineGap=max_gap,
    )
    if line_segments is None:
        return []

    horizontals: list[np.ndarray] = []
    verticals: list[np.ndarray] = []
    for segment in line_segments.reshape(-1, 4):
        angle, length = _normalize_line(segment)
        if length < min_length:
            continue
        if angle <= 20.0:
            horizontals.append(segment.astype(np.float32))
        elif angle >= 70.0:
            verticals.append(segment.astype(np.float32))

    candidates: list[np.ndarray] = []
    for top, bottom in combinations(horizontals[:20], 2):
        top_y = min(float(top[1]), float(top[3]), float(top[1] + top[3]) / 2.0)
        bottom_y = max(float(bottom[1]), float(bottom[3]), float(bottom[1] + bottom[3]) / 2.0)
        if bottom_y - top_y < height * 0.15:
            continue

        for left, right in combinations(verticals[:20], 2):
            left_x = min(float(left[0]), float(left[2]), float(left[0] + left[2]) / 2.0)
            right_x = max(float(right[0]), float(right[2]), float(right[0] + right[2]) / 2.0)
            if right_x - left_x < width * 0.15:
                continue

            tl = _line_intersection(top, left)
            tr = _line_intersection(top, right)
            br = _line_intersection(bottom, right)
            bl = _line_intersection(bottom, left)
            if any(pt is None for pt in (tl, tr, br, bl)):
                continue

            quad = np.vstack([tl, tr, br, bl]).astype(np.float32)
            if np.any(quad[:, 0] < -width * 0.1) or np.any(quad[:, 0] > width * 1.1):
                continue
            if np.any(quad[:, 1] < -height * 0.1) or np.any(quad[:, 1] > height * 1.1):
                continue

            try:
                candidates.append(ensure_valid_quadrilateral(quad, min_area=min_area))
            except ValueError:
                continue

            if len(candidates) >= 24:
                return candidates

    return candidates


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

    ordered = ensure_valid_quadrilateral(quad)
    edge_lengths = np.array(
        [
            np.linalg.norm(ordered[1] - ordered[0]),
            np.linalg.norm(ordered[2] - ordered[1]),
            np.linalg.norm(ordered[2] - ordered[3]),
            np.linalg.norm(ordered[3] - ordered[0]),
        ],
        dtype=np.float32,
    )
    if np.any(edge_lengths < 8.0):
        return -1.0

    pair_ratio_a = float(min(edge_lengths[0], edge_lengths[2]) / max(edge_lengths[0], edge_lengths[2]))
    pair_ratio_b = float(min(edge_lengths[1], edge_lengths[3]) / max(edge_lengths[1], edge_lengths[3]))
    shape_score = (pair_ratio_a + pair_ratio_b) * 0.5

    center = ordered.mean(axis=0)
    image_center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    center_distance = float(np.linalg.norm(center - image_center))
    max_center_distance = max(1.0, float(np.linalg.norm(image_center)))
    center_score = 1.0 - min(1.0, center_distance / max_center_distance)

    border_distances = np.stack(
        [
            ordered[:, 0],
            ordered[:, 1],
            (width - 1) - ordered[:, 0],
            (height - 1) - ordered[:, 1],
        ],
        axis=1,
    ).min(axis=1)
    margin = max(6.0, min(width, height) * 0.03)
    # Strong penalty for candidates that hug the photo edges.
    touching_corners = int(np.sum(border_distances <= margin))
    if touching_corners >= 2:
        border_score = 0.0
    elif touching_corners == 1:
        border_score = 0.2
    else:
        border_score = float(np.clip(border_distances.mean() / max(margin * 4.0, 1.0), 0.0, 1.0))

    bbox_min = ordered.min(axis=0)
    bbox_max = ordered.max(axis=0)
    bbox_width = max(1.0, float(bbox_max[0] - bbox_min[0]))
    bbox_height = max(1.0, float(bbox_max[1] - bbox_min[1]))
    bbox_area_ratio = (bbox_width * bbox_height) / image_area

    # Prefer the main object in the shot rather than a crop that spans nearly the whole photo.
    if bbox_area_ratio > 0.82:
        return -1.0

    # Central artworks/documents are much more likely to be the user's target.
    guide_w = width * 0.22
    guide_h = height * 0.22
    guide_x1 = (width - guide_w) * 0.5
    guide_y1 = (height - guide_h) * 0.5
    guide_x2 = guide_x1 + guide_w
    guide_y2 = guide_y1 + guide_h
    overlap_w = max(0.0, min(float(bbox_max[0]), guide_x2) - max(float(bbox_min[0]), guide_x1))
    overlap_h = max(0.0, min(float(bbox_max[1]), guide_y2) - max(float(bbox_min[1]), guide_y1))
    guide_overlap = (overlap_w * overlap_h) / max(1.0, guide_w * guide_h)

    # Best default target is a medium-to-large centered frame, not the whole scene.
    area_target = 0.28
    area_spread = 0.22
    target_area_score = float(np.exp(-((bbox_area_ratio - area_target) / area_spread) ** 2))

    edge_strengths = []
    contrast_strengths = []
    for index in range(4):
        start = ordered[index]
        end = ordered[(index + 1) % 4]
        xs, ys = _sample_line(scored_edges, start, end)
        edge_strengths.append(float(scored_edges[ys, xs].mean()) / 255.0)

        side = end - start
        side_norm = np.linalg.norm(side)
        if side_norm < 1e-6:
            continue
        normal = np.array([-side[1], side[0]], dtype=np.float32) / side_norm
        midpoint = (start + end) * 0.5
        if np.dot(normal, ordered.mean(axis=0) - midpoint) > 0:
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
    area_score = float(np.sqrt(area_ratio) * 1.6)

    # Final weighted score
    return (area_score +
            center_score * 1.7 +
            border_score * 1.8 +
            guide_overlap * 2.4 +
            target_area_score * 2.6 +
            shape_score * 1.3 +
            edge_score * 3.5 +
            contrast_score * 3.0)


def _detect_best_quad(working: np.ndarray) -> tuple[Optional[np.ndarray], float, str]:
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    masks = _generate_binary_masks(gray)
    min_area = max(2500.0, working.shape[0] * working.shape[1] * 0.04)
    candidates = _extract_candidates(masks, min_area=min_area)
    edge_map = masks[0]
    line_candidates = _extract_line_candidates(gray, edge_map, min_area=min_area)

    best_score = -1.0
    best_quad: Optional[np.ndarray] = None
    best_strategy = "contour"
    for strategy, candidate_list in (("contour", candidates), ("line", line_candidates)):
        for candidate in candidate_list:
            score = _candidate_score(candidate, gray, edge_map)
            if score > best_score:
                best_score = score
                best_quad = candidate
                best_strategy = strategy

    if best_quad is None:
        return None, -1.0, "fallback"

    refined = _refine_corners(best_quad, gray, edge_map)
    refined_score = _candidate_score(refined, gray, edge_map)
    if refined_score >= best_score:
        best_quad = refined
        best_score = refined_score
    return best_quad, best_score, best_strategy


def detect_frame(image: np.ndarray) -> DetectionResult:
    if image is None or image.size == 0:
        raise ValueError("Image is empty.")

    original_height, original_width = image.shape[:2]
    best_quad: Optional[np.ndarray] = None
    best_score = -1.0
    best_strategy = "fallback"

    for max_side in (1800, 1400, 1000):
        working, scale = _resize_for_detection(image, max_side=max_side)
        quad, score, strategy = _detect_best_quad(working)
        if quad is None:
            continue
        if scale != 1.0:
            quad = quad / scale
        if score > best_score:
            best_score = score
            best_quad = quad
            best_strategy = strategy

    confidence = float(np.clip((best_score - 1.5) / 5.2, 0.0, 1.0))
    if best_quad is None or confidence < 0.42:
        fallback = np.asarray(default_points(original_width, original_height), dtype=np.float32)
        fallback = np.asarray(clamp_points(fallback, original_width, original_height), dtype=np.float32)
        return DetectionResult(points=fallback, confidence=confidence, used_fallback=True, strategy="fallback")

    best_quad = np.asarray(clamp_points(best_quad, original_width, original_height), dtype=np.float32)
    return DetectionResult(points=best_quad, confidence=confidence, used_fallback=False, strategy=best_strategy)


def detect_frame_corners(image: np.ndarray) -> np.ndarray:
    return detect_frame(image).points
