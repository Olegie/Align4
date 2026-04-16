"""Main application window."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
from PyQt5.QtCore import QTimer, Qt, QUrl
from PyQt5.QtGui import QImage, QPixmap, QDragEnterEvent, QDropEvent, QKeySequence, QColor, QPainter, QPen
from PyQt5.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QApplication,
    QPushButton,
    QSizePolicy,
    QShortcut,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .api import Align4Engine
from .image_view import ImageView

STYLESHEET = """
QMainWindow {
    background-color: #f8fafc;
}

QWidget {
    font-family: 'Segoe UI', 'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Roboto', sans-serif;
    font-size: 13px;
}

QPushButton {
    background-color: #ffffff;
    border: 1px solid #d1d5db;
    border-radius: 6px;
    padding: 6px 12px;
    color: #374151;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #f3f4f6;
    border-color: #9ca3af;
}

QPushButton:pressed {
    background-color: #e5e7eb;
}

QPushButton:disabled {
    background-color: #f9fafb;
    color: #9ca3af;
    border-color: #e5e7eb;
}

QPushButton#open_btn {
    background-color: #2563eb;
    color: #ffffff;
    border-color: #2563eb;
}

QPushButton#open_btn:hover {
    background-color: #1d4ed8;
}

QPushButton#open_btn:pressed {
    background-color: #1e40af;
}

QComboBox {
    background-color: #ffffff;
    border: 1px solid #d1d5db;
    border-radius: 6px;
    padding: 5px 10px;
    min-width: 100px;
}

QComboBox:hover {
    border-color: #9ca3af;
}

QFrame#panel_frame {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}

QLabel#panel_title {
    font-size: 14px;
    font-weight: 700;
    color: #1e293b;
    padding: 2px 4px;
}

QLabel#status_bar {
    color: #64748b;
    font-size: 12px;
    background-color: #f1f5f9;
    padding: 6px 12px;
    border-top: 1px solid #e2e8f0;
}

QSplitter::handle {
    background-color: transparent;
    width: 8px;
}

QSplitter::handle:hover {
    background-color: #cbd5e1;
}

QPushButton#expand_btn {
    background-color: #8b5cf6;
    color: #ffffff;
    border-color: #8b5cf6;
}

QPushButton#expand_btn:hover {
    background-color: #7c3aed;
}

QPushButton#expand_btn:pressed {
    background-color: #6d28d9;
}

QLineEdit#api_key_input {
    border: 1px solid #d1d5db;
    border-radius: 6px;
    padding: 5px 10px;
    background: #ffffff;
}
"""

class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.engine = Align4Engine()
        self.current_image_path: Optional[Path] = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._refresh_preview)
        
        self._loading_timer = QTimer(self)
        self._loading_timer.timeout.connect(self._update_loading_animation)
        self._loading_angle = 0
        self._is_loading = False
        
        self.setStyleSheet(STYLESHEET)
        self.setAcceptDrops(True)
        self._build_ui()
        self._setup_shortcuts()

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+O"), self, self.open_image)
        QShortcut(QKeySequence("Ctrl+S"), self, self.save_result)
        QShortcut(QKeySequence("Ctrl+R"), self, self.reset_points)
        QShortcut(QKeySequence("Ctrl+Q"), self, self.close)

    def _build_ui(self) -> None:
        self.setWindowTitle("Align4s")
        self.resize(1200, 800)

        central = QWidget()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 0)
        root_layout.setSpacing(16)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(10)

        self.open_button = QPushButton("Open Image")
        self.open_button.setObjectName("open_btn")
        self.reset_button = QPushButton("Reset")
        self.apply_button = QPushButton("Refresh Preview")
        self.rotate_button = QPushButton("Rotate 90°")
        self.ai_expand_button = QPushButton("AI Expand")
        self.ai_expand_button.setObjectName("expand_btn")
        self.save_button = QPushButton("Save Result")

        self.reset_button.setEnabled(False)
        self.apply_button.setEnabled(False)
        self.rotate_button.setEnabled(False)
        self.ai_expand_button.setEnabled(False)
        self.save_button.setEnabled(False)

        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.reset_button)
        toolbar.addWidget(self.apply_button)
        toolbar.addWidget(self.rotate_button)
        toolbar.addWidget(self.ai_expand_button)
        toolbar.addWidget(self.save_button)
        toolbar.addStretch(1)

        self.api_key_input = QLineEdit()
        self.api_key_input.setObjectName("api_key_input")
        self.api_key_input.setPlaceholderText("Gemini API Key...")
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setFixedWidth(180)
        toolbar.addWidget(QLabel("API Key:"))
        toolbar.addWidget(self.api_key_input)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(8)
        splitter.setChildrenCollapsible(False)

        self.image_view = ImageView()
        self.source_panel = self._build_panel("Source Image", self.image_view)

        self.result_label = QLabel("Open an image to preview the aligned result.")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setMinimumSize(320, 240)
        self.result_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.result_label.setStyleSheet(
            "QLabel { background: #f8fafc; border-radius: 6px; color: #94a3b8; font-style: italic; }"
        )
        self.result_panel = self._build_panel("Aligned Result", self.result_label)

        splitter.addWidget(self.source_panel)
        splitter.addWidget(self.result_panel)
        splitter.setSizes([700, 500])

        self.status_label = QLabel("Ready to start. Open an image to begin.")
        self.status_label.setObjectName("status_bar")

        root_layout.addLayout(toolbar)
        root_layout.addWidget(splitter, 1)
        root_layout.addWidget(self.status_label)

        self.setCentralWidget(central)

        self.open_button.clicked.connect(self.open_image)
        self.reset_button.clicked.connect(self.reset_points)
        self.apply_button.clicked.connect(self.apply_transform)
        self.rotate_button.clicked.connect(self.rotate_image)
        self.ai_expand_button.clicked.connect(self.ai_expand)
        self.save_button.clicked.connect(self.save_result)
        self.image_view.pointsChanged.connect(self._on_points_changed)

    def _build_panel(self, title: str, content: QWidget) -> QWidget:
        frame = QFrame()
        frame.setObjectName("panel_frame")

        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        title_label = QLabel(title)
        title_label.setObjectName("panel_title")
        layout.addWidget(title_label)
        layout.addWidget(content, 1)
        return frame

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            self._load_from_path(file_path)

    def rotate_image(self) -> None:
        if not self.image_view.has_image():
            return
        image = self.engine.get_image()
        rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        self.engine.load_image(rotated)
        # Re-detect points or reset them? Resetting is safer after rotation
        detected_points = self.engine.detect_points().tolist()
        self.image_view.set_image(rotated, initial_points=detected_points)
        self._schedule_preview()

    def ai_expand(self) -> None:
        if not self.image_view.has_image():
            return

        api_key = self.api_key_input.text().strip()
        points = self.image_view.points()
        
        # Check if any point is actually outside the current image bounds
        img_h, img_w = self.engine.get_image().shape[:2]
        is_outside = any(p[0] < 0 or p[0] > img_w or p[1] < 0 or p[1] > img_h for p in points)
        
        if not is_outside:
            self.status_label.setText("Drag the blue points outside the photo first to show where AI should extend the image.")
            return

        if len(api_key) < 10:
            self._show_error("Enter a valid Gemini API key before using AI Expand.")
            return

        # Start loading effect
        self._start_loading_effect()
        self.status_label.setText("AI is outpainting the new border areas... please wait.")
        self.ai_expand_button.setEnabled(False)
        QApplication.processEvents()

        try:
            new_source, new_points = self.engine.expand_aligned_result(
                points,
                api_key=api_key,
                use_ai=True,
            )
            
            # Temporarily block signals to avoid status bar overwriting
            self.image_view.blockSignals(True)
            self.image_view.set_image(new_source, initial_points=new_points)
            self.image_view.blockSignals(False)
            
            # The engine already updated its result during expand_aligned_result,
            # so we just need to refresh the preview label
            self._set_result_preview(self.engine.get_result())
            
            self.status_label.setText("AI expansion complete. New outer regions were generated and the original center was preserved.")
        except Exception as exc:
            self._show_error(f"AI expansion failed: {str(exc)}")
            self.status_label.setText("AI expansion failed.")
            self._stop_loading_effect()
        finally:
            self.ai_expand_button.setEnabled(True)

    def _start_loading_effect(self) -> None:
        self._is_loading = True
        self._loading_angle = 0
        
        # Create a blurry version of the current result if it exists
        try:
            current_result = self.engine.get_result()
            blurred = cv2.GaussianBlur(current_result, (25, 25), 0)
            self._set_result_preview(blurred)
        except Exception:
            pass
        
        self._loading_timer.start(50) # 20 FPS

    def _stop_loading_effect(self) -> None:
        self._is_loading = False
        self._loading_timer.stop()

    def _update_loading_animation(self) -> None:
        if not self._is_loading:
            return
            
        self._loading_angle = (self._loading_angle + 30) % 360
        
        # Draw a loader on top of the current pixmap
        pixmap = self.result_label.pixmap()
        if not pixmap or pixmap.isNull():
            return
            
        temp_pixmap = pixmap.copy()
        painter = QPainter(temp_pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # Center of the label
        center = temp_pixmap.rect().center()
        
        # Draw semi-transparent overlay
        painter.setBrush(QColor(255, 255, 255, 100))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(center, 40, 40)
        
        # Draw spinning arc
        pen = QPen(QColor("#8b5cf6"), 5)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        
        painter.drawArc(
            center.x() - 30, center.y() - 30, 60, 60,
            -self._loading_angle * 16, 120 * 16
        )
        
        painter.end()
        self.result_label.setPixmap(temp_pixmap)

    def open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if path:
            self._load_from_path(path)

    def _load_from_path(self, path: str) -> None:
        try:
            image = self.engine.load_image(path)
        except Exception as exc:  # pragma: no cover - Qt dialog flow
            self._show_error(str(exc))
            return

        self.current_image_path = Path(path)
        detected_points = self.engine.detect_points().tolist()
        self.image_view.set_image(image, initial_points=detected_points)
        self._clear_result_preview()
        self.reset_button.setEnabled(True)
        self.apply_button.setEnabled(True)
        self.rotate_button.setEnabled(True)
        self.ai_expand_button.setEnabled(True)
        self.status_label.setText(self._detection_status_message(self.current_image_path.name))
        self._schedule_preview()

    def reset_points(self) -> None:
        self.image_view.reset_points()
        if self.engine.used_detection_fallback:
            self.status_label.setText("Handles reset to the default manual positions.")
        else:
            self.status_label.setText("Handles reset to the detected frame.")
        self._schedule_preview()

    def apply_transform(self) -> None:
        self._refresh_preview(show_errors=True)

    def save_result(self) -> None:
        if self.current_image_path is None:
            self._show_error("Open and align an image before saving.")
            return

        default_name = self.current_image_path.with_name(f"{self.current_image_path.stem}_aligned.png")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Result",
            str(default_name),
            "PNG (*.png);;JPEG (*.jpg *.jpeg)",
        )
        if not path:
            return

        try:
            saved_path = self.engine.save_result(path)
        except Exception as exc:  # pragma: no cover - Qt dialog flow
            self._show_error(str(exc))
            return

        self.status_label.setText(f"Saved result to: {saved_path}")

    def _on_points_changed(self, points) -> None:
        del points
        if self.image_view.has_image():
            self.status_label.setText("Adjust the 4 visible handles; preview updates automatically.")
            self._schedule_preview()

    def _schedule_preview(self) -> None:
        if self.image_view.has_image():
            self._preview_timer.start(45)

    def _refresh_preview(self, show_errors: bool = False) -> None:
        if not self.image_view.has_image():
            return
        try:
            result = self.engine.transform(self.image_view.points())
        except Exception as exc:
            if show_errors:
                self._show_error(str(exc))
            return

        self._set_result_preview(result)
        self.save_button.setEnabled(True)
        height, width = result.shape[:2]
        self.status_label.setText(f"Live preview: {width} x {height}. Fine-tune the handles or save the result.")

    def _detection_status_message(self, name: str) -> str:
        confidence_pct = int(round(self.engine.detection_confidence * 100))
        strategy_map = {
            "contour": "contour AI",
            "line": "line AI",
            "fallback": "manual fallback",
        }
        strategy_label = strategy_map.get(self.engine.detection_strategy, self.engine.detection_strategy)

        if self.engine.used_detection_fallback:
            return (
                f"Opened: {name}. Auto-detect was unsure ({confidence_pct}%), "
                "so safe manual handles were placed."
            )

        if self.engine.detection_confidence >= 0.8:
            tone = "Locked onto the frame strongly"
        elif self.engine.detection_confidence >= 0.6:
            tone = "Found a solid starting frame"
        else:
            tone = "Found a usable starting frame"

        return f"Opened: {name}. {tone} via {strategy_label} ({confidence_pct}% confidence)."

    def _set_result_preview(self, image: np.ndarray) -> None:
        self._stop_loading_effect()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        q_image = QImage(rgb.data, width, height, channels * width, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image.copy())
        scaled = pixmap.scaled(
            self.result_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.result_label.setPixmap(scaled)
        self.result_label.setText("")

    def _clear_result_preview(self) -> None:
        self.result_label.clear()
        if self.image_view.has_image():
            self.result_label.setText("Generating preview...")
        else:
            self.result_label.setText("Open an image to preview the aligned result.")

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        try:
            result = self.engine.get_result()
        except Exception:
            return
        self._set_result_preview(result)

    def _show_error(self, message: str) -> None:
        QMessageBox.critical(self, "Align4s", message)
