"""Image view widget with draggable corner handles."""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import QWidget

from .geometry import Point, clamp_point, clamp_points, default_points


class ImageView(QWidget):
    pointsChanged = pyqtSignal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setMouseTracking(True)

        self._image: Optional[np.ndarray] = None
        self._pixmap: Optional[QPixmap] = None
        self._points: List[Point] = []
        self._initial_points: List[Point] = []
        self._active_index: Optional[int] = None
        self._drag_radius = 12.0
        self._display_rect = QRectF()

    def has_image(self) -> bool:
        return self._image is not None and self._pixmap is not None

    def points(self) -> List[Point]:
        return list(self._points)

    def set_image(self, image: np.ndarray, initial_points: Optional[List[Point]] = None) -> None:
        self._image = image.copy()
        self._pixmap = self._to_pixmap(self._image)
        height, width = self._image.shape[:2]
        points = initial_points if initial_points is not None else default_points(width, height)
        self._initial_points = clamp_points(points, width, height)
        self._points = list(self._initial_points)
        self._active_index = None
        self.update()
        self.pointsChanged.emit(self.points())

    def set_points(self, points: List[Point]) -> None:
        if self._image is None:
            return
        height, width = self._image.shape[:2]
        self._points = clamp_points(points, width, height)
        self.update()
        self.pointsChanged.emit(self.points())

    def reset_points(self) -> None:
        if self._image is None:
            return
        self._points = list(self._initial_points)
        self._active_index = None
        self.update()
        self.pointsChanged.emit(self.points())

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        if not self.has_image():
            painter.setPen(QColor("#94a3b8"))
            font = painter.font()
            font.setPointSize(11)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter, "Open an image to start aligning.")
            return

        assert self._pixmap is not None
        self._display_rect = self._fit_rect(self._pixmap.width(), self._pixmap.height())

        # Draw a subtle shadow for the image
        shadow_rect = self._display_rect.translated(2, 2)
        painter.fillRect(shadow_rect, QColor(0, 0, 0, 20))
        painter.drawPixmap(self._display_rect.toRect(), self._pixmap)

        if len(self._points) != 4:
            return

        display_points = [self._image_to_widget(point) for point in self._points]

        contour_path = QPainterPath()
        contour_path.moveTo(display_points[0])
        for point in display_points[1:]:
            contour_path.lineTo(point)
        contour_path.closeSubpath()

        # Fill with a more modern semi-transparent color (Indigo/Blue)
        painter.fillPath(contour_path, QColor(37, 99, 235, 40))

        # Draw the contour line
        pen = QPen(QColor("#2563eb"), 2)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        painter.drawPath(contour_path)

        # Draw the handles
        for index, point in enumerate(display_points):
            is_active = index == self._active_index

            # Outer glow/shadow for the handle
            glow_color = QColor(37, 99, 235, 60) if not is_active else QColor(220, 38, 38, 60)
            painter.setBrush(glow_color)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(point, self._drag_radius + 2, self._drag_radius + 2)

            # Main handle circle
            handle_color = QColor("#2563eb") if not is_active else QColor("#dc2626")
            painter.setBrush(handle_color)
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawEllipse(point, self._drag_radius, self._drag_radius)

            # Inner dot
            painter.setBrush(QColor("#ffffff"))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(point, 3, 3)

        # Draw magnifier if a point is being dragged
        if self._active_index is not None and self._image is not None:
            self._draw_magnifier(painter, self._active_index)

    def _draw_magnifier(self, painter: QPainter, index: int) -> None:
        point = self._points[index]
        img_h, img_w = self._image.shape[:2]

        # Magnifier settings
        mag_size = 180  # size of the magnifier window in widget pixels
        zoom = 4.0      # zoom level
        radius = mag_size // 2

        # Source rect in image coordinates
        src_size = mag_size / zoom
        src_x = point[0] - src_size / 2
        src_y = point[1] - src_size / 2

        # Clamp src_rect to image bounds
        src_x1 = int(max(0, src_x))
        src_y1 = int(max(0, src_y))
        src_x2 = int(min(img_w, src_x + src_size))
        src_y2 = int(min(img_h, src_y + src_size))

        if src_x2 <= src_x1 or src_y2 <= src_y1:
            return

        # Extract and zoom
        crop = self._image[src_y1:src_y2, src_x1:src_x2]
        zoom_pixmap = self._to_pixmap(crop)

        # Magnifier position in widget: offset from the handle
        handle_pos = self._image_to_widget(point)
        mag_pos = handle_pos + QPointF(60, -60)

        # Ensure magnifier doesn't go off-screen
        if mag_pos.x() + radius > self.width():
            mag_pos.setX(handle_pos.x() - 60 - radius)
        if mag_pos.y() - radius < 0:
            mag_pos.setY(handle_pos.y() + 60 + radius)

        # Draw the magnifier
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)

        # Circular clip path
        clip_path = QPainterPath()
        clip_path.addEllipse(mag_pos, radius, radius)
        painter.setClipPath(clip_path)

        # Draw the zoomed image
        target_rect = QRectF(mag_pos.x() - radius, mag_pos.y() - radius, mag_size, mag_size)
        # We need to adjust target_rect if the crop was smaller than src_size due to clamping
        actual_w = (src_x2 - src_x1) * zoom
        actual_h = (src_y2 - src_y1) * zoom
        offset_x = (src_x1 - src_x) * zoom
        offset_y = (src_y1 - src_y) * zoom
        draw_rect = QRectF(target_rect.left() + offset_x, target_rect.top() + offset_y, actual_w, actual_h)

        painter.fillRect(target_rect, Qt.black)
        painter.drawPixmap(draw_rect.toRect(), zoom_pixmap)

        # Crosshair in magnifier
        painter.setPen(QPen(QColor(255, 255, 255, 180), 1, Qt.DashLine))
        painter.drawLine(QPointF(mag_pos.x() - radius, mag_pos.y()), QPointF(mag_pos.x() + radius, mag_pos.y()))
        painter.drawLine(QPointF(mag_pos.x(), mag_pos.y() - radius), QPointF(mag_pos.x(), mag_pos.y() + radius))

        # Red center dot
        painter.setBrush(QColor("#dc2626"))
        painter.setPen(QPen(Qt.white, 1))
        painter.drawEllipse(mag_pos, 4, 4)

        painter.restore()

        # Magnifier border and shadow
        painter.setPen(QPen(QColor("#ffffff"), 3))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(mag_pos, radius, radius)

        painter.setPen(QPen(QColor(0, 0, 0, 100), 1))
        painter.drawEllipse(mag_pos, radius + 2, radius + 2)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if not self.has_image() or event.button() != Qt.LeftButton:
            return
        index = self._hit_test(event.localPos())
        if index is not None:
            self._active_index = index
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self.has_image():
            return

        if self._active_index is not None and event.buttons() & Qt.LeftButton:
            point = self._widget_to_image(event.localPos())
            if point is not None and self._image is not None:
                height, width = self._image.shape[:2]
                # Allow points to be dragged up to 40% outside the image
                margin_x = width * 0.4
                margin_y = height * 0.4
                clamped = clamp_point(point, width, height, margin=max(margin_x, margin_y))
                self._points[self._active_index] = clamped
                self.update()
                self.pointsChanged.emit(self.points())
                return

        hover_index = self._hit_test(event.localPos())
        self.setCursor(Qt.OpenHandCursor if hover_index is not None else Qt.ArrowCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._active_index = None
            self.setCursor(Qt.ArrowCursor)
            self.update()

    def _hit_test(self, widget_pos: QPointF) -> Optional[int]:
        if len(self._points) != 4:
            return None
        for index, point in enumerate(self._points):
            display_point = self._image_to_widget(point)
            distance = ((display_point.x() - widget_pos.x()) ** 2 + (display_point.y() - widget_pos.y()) ** 2) ** 0.5
            if distance <= self._drag_radius + 4.0:
                return index
        return None

    def _fit_rect(self, image_width: int, image_height: int) -> QRectF:
        # Increase margin to show points outside the image
        available = self.rect().adjusted(100, 100, -100, -100)
        scale = min(available.width() / image_width, available.height() / image_height)
        scale = max(scale, 0.01)
        width = image_width * scale
        height = image_height * scale
        x = available.x() + (available.width() - width) / 2.0
        y = available.y() + (available.height() - height) / 2.0
        return QRectF(x, y, width, height)

    def _image_to_widget(self, point: Point) -> QPointF:
        if self._image is None:
            return QPointF()
        height, width = self._image.shape[:2]
        rect = self._display_rect if not self._display_rect.isNull() else self._fit_rect(width, height)
        x = rect.left() + (point[0] / max(1.0, width - 1)) * rect.width()
        y = rect.top() + (point[1] / max(1.0, height - 1)) * rect.height()
        return QPointF(x, y)

    def _widget_to_image(self, point: QPointF) -> Optional[Point]:
        if self._image is None:
            return None
        height, width = self._image.shape[:2]
        rect = self._display_rect if not self._display_rect.isNull() else self._fit_rect(width, height)
        if rect.width() <= 0 or rect.height() <= 0:
            return None
        x = (point.x() - rect.left()) / rect.width()
        y = (point.y() - rect.top()) / rect.height()
        return x * (width - 1), y * (height - 1)

    @staticmethod
    def _to_pixmap(image: np.ndarray) -> QPixmap:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        bytes_per_line = channels * width
        q_image = QImage(rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(q_image.copy())
