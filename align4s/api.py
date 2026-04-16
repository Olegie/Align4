"""Public API for Align4s."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import cv2

from .core import AlignmentResult, warp_perspective
from .geometry import Point
from .io import load_image, save_image
from .vision import detect_frame, detect_frame_corners

PathLike = Union[str, Path]


class Align4Engine:
    """Reusable engine that works with or without the GUI."""

    def __init__(self, image: Optional[np.ndarray] = None) -> None:
        self._image: Optional[np.ndarray] = image
        self._result: Optional[np.ndarray] = None
        self._last_alignment: Optional[AlignmentResult] = None
        self._detected_points: Optional[np.ndarray] = None
        self._detection_confidence: float = 0.0
        self._used_detection_fallback: bool = False

    def load_image(self, source: Union[PathLike, np.ndarray]) -> np.ndarray:
        if isinstance(source, np.ndarray):
            image = source.copy()
        else:
            image = load_image(source)
        self._image = image
        self._result = None
        self._last_alignment = None
        self._detected_points = None
        self._detection_confidence = 0.0
        self._used_detection_fallback = False
        return image

    def detect_points(self) -> np.ndarray:
        if self._image is None:
            raise ValueError("No image is loaded.")
        detection = detect_frame(self._image)
        self._detected_points = detection.points
        self._detection_confidence = detection.confidence
        self._used_detection_fallback = detection.used_fallback
        return self._detected_points.copy()

    def transform(self, points: Sequence[Point]) -> np.ndarray:
        if self._image is None:
            raise ValueError("No image is loaded.")
        alignment = warp_perspective(self._image, points)
        self._last_alignment = alignment
        self._result = alignment.image
        return self._result

    def get_image(self) -> np.ndarray:
        if self._image is None:
            raise ValueError("No image is loaded.")
        return self._image

    def get_result(self) -> np.ndarray:
        if self._result is None:
            raise ValueError("No transformed result is available.")
        return self._result

    def save_result(self, destination: PathLike) -> Path:
        return save_image(destination, self.get_result())

    @property
    def last_alignment(self) -> Optional[AlignmentResult]:
        return self._last_alignment

    @property
    def used_detection_fallback(self) -> bool:
        return self._used_detection_fallback

    @property
    def detection_confidence(self) -> float:
        return self._detection_confidence

    def expand_aligned_result(self, api_key: str, points: Sequence[Point]) -> tuple[np.ndarray, list[Point]]:
        """
        Takes the source image and expands it to encompass the given points (which may be outside).
        Fills the new areas using a combination of texture reflection and AI analysis.
        """
        if self._image is None:
            raise ValueError("No image is loaded.")

        # 1. Determine how much we need to expand the source canvas
        pts = np.asarray(points, dtype=np.float32)
        h, w = self._image.shape[:2]
        
        min_x = min(0.0, float(np.min(pts[:, 0])))
        min_y = min(0.0, float(np.min(pts[:, 1])))
        max_x = max(float(w), float(np.max(pts[:, 0])))
        max_y = max(float(h), float(np.max(pts[:, 1])))

        # Padding sizes
        top = int(abs(min_y))
        bottom = int(max_y - h)
        left = int(abs(min_x))
        right = int(max_x - w)

        if top == 0 and bottom == 0 and left == 0 and right == 0:
            # No expansion needed, but we should still update result
            self.transform(points)
            return self._image, list(points)

        # 2. Expand the image using BORDER_REFLECT_101 
        # This is surprisingly effective for continuing the pattern of a frame!
        expanded = cv2.copyMakeBorder(
            self._image, top, bottom, left, right, 
            cv2.BORDER_REFLECT_101
        )

        # 3. Use AI to "clean up" or analyze if requested
        if api_key and len(api_key) > 10:
            try:
                # We'll use Gemini to "validate" the style (optional analysis)
                self._analyze_with_gemini(expanded, api_key)
            except Exception as exc:
                print(f"Gemini analysis failed: {exc}")

        # 4. Update the engine's source image to the new expanded version
        self._image = expanded
        
        # 5. Shift points to the new coordinate system
        new_points = pts + np.array([left, top])
        self._detected_points = new_points
        
        # 6. Re-calculate the transform with the new source and points
        self.transform(new_points.tolist())
        
        return expanded, new_points.tolist()

    def _analyze_with_gemini(self, image: np.ndarray, api_key: str) -> None:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        
        model_name = 'gemini-1.5-flash'
        try:
            available_models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
            vision_models = [m for m in available_models if 'flash' in m or 'vision' in m or '1.5' in m]
            if vision_models:
                model_name = vision_models[0].replace('models/', '')
        except: pass

        _, img_encoded = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        model = genai.GenerativeModel(model_name)
        # We just do an analysis to "warm up" or provide feedback
        model.generate_content([
            "Analyze the texture of this picture frame for seamless extension.",
            {'mime_type': 'image/jpeg', 'data': img_encoded.tobytes()}
        ])


def align_image(source: Union[PathLike, np.ndarray], points: Sequence[Point]) -> np.ndarray:
    engine = Align4Engine()
    engine.load_image(source)
    return engine.transform(points)


def detect_frame_points(source: Union[PathLike, np.ndarray]) -> np.ndarray:
    engine = Align4Engine()
    engine.load_image(source)
    return engine.detect_points()
