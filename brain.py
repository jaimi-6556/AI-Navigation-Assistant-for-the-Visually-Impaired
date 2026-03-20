import cv2
import numpy as np
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from detector import Detection, KNOWN_WIDTHS_CM


@dataclass
class BrainConfig:
    alert_distance_cm: float = 150.0
    warning_distance_cm: float = 300.0
    default_object_width_cm: float = 30.0
    distance_smoothing_window: int = 5
    font_scale: float = 0.55
    font_thickness: int = 1
    box_thickness: int = 2
    color_close:   Tuple = (0,  0,   255)
    color_warning: Tuple = (0, 165,  255)
    color_normal:  Tuple = (0, 200,   80)
    color_unknown: Tuple = (180, 180, 180)


@dataclass
class SceneSnapshot:
    timestamp: float
    detections: List[Detection]
    object_counts: Dict[str, int]
    closest_object: Optional[Detection]
    fps: float

    def summary(self) -> str:
        lines = [f"── Scene @ {time.strftime('%H:%M:%S', time.localtime(self.timestamp))} ──"]
        lines.append(f"  FPS: {self.fps:.1f}")
        for label, count in sorted(self.object_counts.items()):
            lines.append(f"  {label}: {count}")
        if self.closest_object:
            lines.append(f"  Closest: {self.closest_object}")
        return "\n".join(lines)


class Brain:
    def __init__(self, config: BrainConfig = BrainConfig()):
        self.config = config
        self._dist_history: Dict[int, List[float]] = defaultdict(list)
        self._frame_id = 0

    def process(self, detections: List[Detection], focal_length_px: float,
                known_widths: Optional[Dict[str, float]] = None) -> List[Detection]:
        kw = known_widths if known_widths else KNOWN_WIDTHS_CM
        for det in detections:
            real_width = kw.get(det.label.lower(), self.config.default_object_width_cm)
            pixel_width = det.bbox.width
            if pixel_width > 0 and focal_length_px > 0:
                raw_dist = (real_width * focal_length_px) / pixel_width
                det.distance_cm = self._smooth(det.track_id, raw_dist)
            else:
                det.distance_cm = None
        self._frame_id += 1
        return detections

    def snapshot(self, detections: List[Detection], fps: float) -> SceneSnapshot:
        counts: Dict[str, int] = defaultdict(int)
        for d in detections:
            counts[d.label] += 1
        closest = None
        min_dist = float("inf")
        for d in detections:
            if d.distance_cm is not None and d.distance_cm < min_dist:
                min_dist = d.distance_cm
                closest  = d
        return SceneSnapshot(timestamp=time.time(), detections=detections,
                             object_counts=dict(counts), closest_object=closest, fps=fps)

    def annotate(self, frame: np.ndarray, detections: List[Detection], fps: float = 0.0) -> np.ndarray:
        out = frame.copy()
        for det in detections:
            color = self._pick_color(det)
            bx = det.bbox
            cv2.rectangle(out, (bx.x1, bx.y1), (bx.x2, bx.y2), color, self.config.box_thickness)
            dist_txt = f" | {det.distance_cm/100:.2f}m" if det.distance_cm else ""
            id_txt   = f"#{det.track_id} " if det.track_id is not None else ""
            label    = f"{id_txt}{det.label} {det.confidence:.0%}{dist_txt}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                                  self.config.font_scale, self.config.font_thickness)
            pad = 4
            cv2.rectangle(out, (bx.x1, bx.y1 - th - baseline - pad * 2),
                          (bx.x1 + tw + pad * 2, bx.y1), color, -1)
            cv2.putText(out, label, (bx.x1 + pad, bx.y1 - baseline - pad),
                        cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale,
                        (255, 255, 255), self.config.font_thickness, cv2.LINE_AA)
            if det.distance_cm and det.distance_cm < self.config.alert_distance_cm:
                self._draw_badge(out, bx.x2, bx.y1, "CLOSE", (0, 0, 220))
        self._draw_hud(out, detections, fps)
        return out

    def _smooth(self, track_id: Optional[int], distance: float) -> float:
        if track_id is None:
            return distance
        history = self._dist_history[track_id]
        history.append(distance)
        if len(history) > self.config.distance_smoothing_window:
            history.pop(0)
        return float(np.mean(history))

    def _pick_color(self, det: Detection) -> Tuple:
        if det.distance_cm is None:
            return self.config.color_unknown
        if det.distance_cm < self.config.alert_distance_cm:
            return self.config.color_close
        if det.distance_cm < self.config.warning_distance_cm:
            return self.config.color_warning
        return self.config.color_normal

    def _draw_badge(self, frame: np.ndarray, x: int, y: int, text: str, color: Tuple):
        fs = self.config.font_scale * 0.85
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        pad = 3
        cv2.rectangle(frame, (x - tw - pad*2, y - th - bl - pad*2), (x, y), color, -1)
        cv2.putText(frame, text, (x - tw - pad, y - bl - pad),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_hud(self, frame: np.ndarray, detections: List[Detection], fps: float):
        lines = [f"FPS: {fps:.1f}", f"Objects: {len(detections)}"]
        unique = {}
        for d in detections:
            unique[d.label] = unique.get(d.label, 0) + 1
        for label, cnt in sorted(unique.items()):
            dist_vals = [d.distance_cm for d in detections if d.label == label and d.distance_cm]
            dist_str = (f" | closest {min(dist_vals)/100:.1f}m" if dist_vals else "")
            lines.append(f"  {label}x{cnt}{dist_str}")
        panel_h = len(lines) * 20 + 12
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (250, panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (6, 18 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 240, 200), 1, cv2.LINE_AA)
