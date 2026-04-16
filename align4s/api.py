"""Public API for Align4s."""

from __future__ import annotations

from pathlib import Path
import base64
import json
from typing import Optional, Sequence, Union
from urllib import error, request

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
        self._detection_strategy: str = "fallback"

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
        self._detection_strategy = "fallback"
        return image

    def detect_points(self) -> np.ndarray:
        if self._image is None:
            raise ValueError("No image is loaded.")
        detection = detect_frame(self._image)
        self._detected_points = detection.points
        self._detection_confidence = detection.confidence
        self._used_detection_fallback = detection.used_fallback
        self._detection_strategy = detection.strategy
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

    @property
    def detection_strategy(self) -> str:
        return self._detection_strategy

    def expand_aligned_result(
        self,
        points: Sequence[Point],
        api_key: Optional[str] = None,
        use_ai: bool = False,
    ) -> tuple[np.ndarray, list[Point]]:
        """
        Expands the source image to encompass the given points.
        When `use_ai` is enabled and an API key is provided, Gemini image editing
        is used to synthesize the newly added border regions.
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

        reflected = cv2.copyMakeBorder(
            self._image, top, bottom, left, right, 
            cv2.BORDER_REFLECT_101
        )

        if use_ai:
            if not api_key or len(api_key.strip()) < 10:
                raise ValueError("Enter a valid Gemini API key to use AI expansion.")
            expanded = self._expand_with_gemini(
                source_image=self._image,
                reflected_image=reflected,
                api_key=api_key.strip(),
                padding=(top, bottom, left, right),
            )
        else:
            expanded = reflected

        # 3. Update the engine's source image to the new expanded version
        self._image = expanded
        
        # 4. Shift points to the new coordinate system
        new_points = pts + np.array([left, top])
        self._detected_points = new_points
        
        # 5. Re-calculate the transform with the new source and points
        self.transform(new_points.tolist())
        
        return expanded, new_points.tolist()

    def _expand_with_gemini(
        self,
        source_image: np.ndarray,
        reflected_image: np.ndarray,
        api_key: str,
        padding: tuple[int, int, int, int],
    ) -> np.ndarray:
        top, bottom, left, right = padding
        height, width = reflected_image.shape[:2]

        masked_canvas = reflected_image.copy()
        missing_mask = np.zeros((height, width), dtype=np.uint8)

        if top > 0:
            missing_mask[:top, :] = 255
        if bottom > 0:
            missing_mask[height - bottom :, :] = 255
        if left > 0:
            missing_mask[:, :left] = 255
        if right > 0:
            missing_mask[:, width - right :] = 255

        # Paint missing regions bright magenta so the model can target them precisely.
        masked_canvas[missing_mask > 0] = (255, 0, 255)

        original_rgb = cv2.cvtColor(source_image, cv2.COLOR_BGR2RGB)
        canvas_rgb = cv2.cvtColor(masked_canvas, cv2.COLOR_BGR2RGB)

        original_bytes = self._encode_png_bytes(original_rgb)
        canvas_bytes = self._encode_png_bytes(canvas_rgb)

        prompt = (
            "You are extending a photo outward. "
            "Image 1 is the original photo. "
            "Image 2 is a larger canvas where bright magenta areas mark missing border regions outside the original photo. "
            "Replace only the bright magenta regions with realistic new image content that continues naturally from the nearby pixels. "
            "Keep all non-magenta content unchanged. "
            "Do not mirror or duplicate obvious patterns. "
            "Preserve the original frame geometry, painting details, lighting, and perspective. "
            "The result must look like a natural outpainting of the original scene."
        )

        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": base64.b64encode(original_bytes).decode("ascii"),
                            }
                        },
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": base64.b64encode(canvas_bytes).decode("ascii"),
                            }
                        },
                        {"text": prompt},
                    ]
                }
            ]
        }

        model_names = [
            "gemini-2.5-flash-image",
            "gemini-3.1-flash-image-preview",
            "gemini-3-pro-image-preview",
        ]
        response_data: Optional[dict] = None
        last_error: Optional[Exception] = None
        quota_errors: list[str] = []

        for model_name in model_names:
            try:
                response_data = self._call_gemini_image_model(model_name, payload, api_key)
                break
            except RuntimeError as exc:
                last_error = exc
                message = str(exc)
                if "HTTP 429" in message or "RESOURCE_EXHAUSTED" in message:
                    quota_errors.append(f"{model_name}: quota exhausted")
                    continue
                raise

        if response_data is None:
            if quota_errors:
                raise RuntimeError(
                    "Gemini image quota is exhausted for this API key. "
                    "Try again later, switch to a billed Google AI plan, or use another key. "
                    f"Tried models: {', '.join(model_names)}."
                ) from last_error
            if last_error is not None:
                raise last_error
            raise RuntimeError("Gemini image request failed before any model response was received.")

        image_bytes = self._extract_first_image_bytes(response_data)
        ai_rgb = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if ai_rgb is None:
            raise RuntimeError("Gemini returned an unreadable image.")

        if ai_rgb.shape[:2] != (height, width):
            ai_rgb = cv2.resize(ai_rgb, (width, height), interpolation=cv2.INTER_CUBIC)

        # Keep the original central region exact; use AI only for the newly added areas.
        composited = reflected_image.copy()
        composited[missing_mask > 0] = ai_rgb[missing_mask > 0]
        return composited

    @staticmethod
    def _call_gemini_image_model(model_name: str, payload: dict, api_key: str) -> dict:
        req = request.Request(
            url=f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=90) as response:
                return json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(Align4Engine._format_gemini_http_error(exc.code, details, model_name)) from exc
        except error.URLError as exc:
            raise RuntimeError(f"Gemini request failed for {model_name}: {exc.reason}") from exc

    @staticmethod
    def _format_gemini_http_error(status_code: int, details: str, model_name: str) -> str:
        try:
            parsed = json.loads(details)
        except json.JSONDecodeError:
            parsed = None

        if parsed:
            err = parsed.get("error") or {}
            message = err.get("message")
            status = err.get("status")
            if status_code == 429:
                return (
                    f"Gemini quota exhausted for {model_name}. "
                    "This API key currently has no available image-generation quota."
                )
            if message:
                return f"Gemini request failed for {model_name}: HTTP {status_code} ({status or 'error'}): {message}"

        return f"Gemini request failed for {model_name}: HTTP {status_code}."

    @staticmethod
    def _encode_png_bytes(image_rgb: np.ndarray) -> bytes:
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Failed to encode image for Gemini.")
        return encoded.tobytes()

    @staticmethod
    def _extract_first_image_bytes(response_data: dict) -> bytes:
        candidates = response_data.get("candidates") or []
        for candidate in candidates:
            content = candidate.get("content") or {}
            for part in content.get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    return base64.b64decode(inline["data"])
        raise RuntimeError("Gemini did not return an image.")


def align_image(source: Union[PathLike, np.ndarray], points: Sequence[Point]) -> np.ndarray:
    engine = Align4Engine()
    engine.load_image(source)
    return engine.transform(points)


def detect_frame_points(source: Union[PathLike, np.ndarray]) -> np.ndarray:
    engine = Align4Engine()
    engine.load_image(source)
    return engine.detect_points()
