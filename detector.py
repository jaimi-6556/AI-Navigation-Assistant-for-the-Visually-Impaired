import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[Detector] WARNING: ultralytics not installed. Run: pip install ultralytics")


@dataclass
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: BoundingBox
    distance_cm: Optional[float] = None
    track_id: Optional[int] = None

    def __str__(self):
        dist_str = f" | {self.distance_cm:.1f} cm" if self.distance_cm else ""
        id_str   = f" [ID {self.track_id}]" if self.track_id is not None else ""
        return f"{self.label}{id_str} ({self.confidence:.0%}){dist_str}"


KNOWN_WIDTHS_CM: dict[str, float] = {
    "person":        50.0,
    "car":          180.0,
    "truck":        250.0,
    "bus":          260.0,
    "motorbike":     80.0,
    "bicycle":       60.0,
    "cat":           25.0,
    "dog":           40.0,
    "bottle":         7.0,
    "cup":            8.0,
    "chair":         50.0,
    "laptop":        35.0,
    "cell phone":     7.0,
    "book":          15.0,
    "backpack":      30.0,
    "umbrella":      90.0,
    "traffic light": 30.0,
    "stop sign":     60.0,
    "fire hydrant":  20.0,
    "keyboard":      40.0,
    "mouse":         12.0,
    "monitor":       50.0,
    "tv":            80.0,
}


class Detector:
    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.45,
                 iou: float = 0.45, device: str = "cpu", classes: Optional[List[int]] = None):
        if not YOLO_AVAILABLE:
            raise RuntimeError("ultralytics package is required. Run: pip install ultralytics")
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.classes = classes
        self._model_name = model_name
        print(f"[Detector] Loading {model_name} on {device} …")
        self.model = YOLO(model_name)
        print(f"[Detector] Model ready — {len(self.model.names)} classes.")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            source=frame, conf=self.confidence, iou=self.iou,
            device=self.device, classes=self.classes, verbose=False)
        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf  = float(box.conf[0])
                cls   = int(box.cls[0])
                label = self.model.names[cls]
                track_id = int(box.id[0]) if box.id is not None else None
                detections.append(Detection(label=label, confidence=conf,
                                            bbox=BoundingBox(x1, y1, x2, y2), track_id=track_id))
        return detections

    def detect_and_track(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.track(
            source=frame, conf=self.confidence, iou=self.iou,
            device=self.device, classes=self.classes, persist=True, verbose=False)
        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf  = float(box.conf[0])
                cls   = int(box.cls[0])
                label = self.model.names[cls]
                track_id = int(box.id[0]) if box.id is not None else None
                detections.append(Detection(label=label, confidence=conf,
                                            bbox=BoundingBox(x1, y1, x2, y2), track_id=track_id))
        return detections

    @property
    def class_names(self) -> dict:
        return self.model.names
