import cv2
import threading
import time
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class CameraConfig:
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    focal_length_px: float = 800.0
    sensor_width_mm: float = 4.8


class Camera:
    def __init__(self, config: CameraConfig = CameraConfig()):
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._frame_count = 0
        self._fps_actual = 0.0
        self._last_fps_time = time.time()

    def start(self) -> bool:
        self._cap = cv2.VideoCapture(self.config.camera_index)
        if not self._cap.isOpened():
            print(f"[Camera] ERROR: Cannot open camera index {self.config.camera_index}")
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        for _ in range(5):
            self._cap.read()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        print(f"[Camera] Started — {self.config.width}×{self.config.height} @ {self.config.fps} fps")
        return True

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
        print("[Camera] Stopped.")

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def fps(self) -> float:
        return self._fps_actual

    @property
    def resolution(self) -> Tuple[int, int]:
        return (self.config.width, self.config.height)

    def calibrate_focal_length(self, known_distance_cm: float,
                                known_width_cm: float,
                                measured_pixel_width: float) -> float:
        focal_length = (measured_pixel_width * known_distance_cm) / known_width_cm
        self.config.focal_length_px = focal_length
        print(f"[Camera] Focal length calibrated: {focal_length:.2f} px")
        return focal_length

    def _capture_loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
            self._frame_count += 1
            now = time.time()
            elapsed = now - self._last_fps_time
            if elapsed >= 1.0:
                self._fps_actual = self._frame_count / elapsed
                self._frame_count = 0
                self._last_fps_time = now
