import argparse
import sys
import time
import cv2

from camera   import Camera, CameraConfig
from detector import Detector
from brain    import Brain, BrainConfig


def parse_args():
    p = argparse.ArgumentParser(description="Object Detection + Distance Estimation System")
    p.add_argument("--camera",  type=int,   default=0)
    p.add_argument("--source",  type=str,   default=None)
    p.add_argument("--width",   type=int,   default=1280)
    p.add_argument("--height",  type=int,   default=720)
    p.add_argument("--fps",     type=int,   default=30)
    p.add_argument("--model",   type=str,   default="yolov8n.pt")
    p.add_argument("--conf",    type=float, default=0.45)
    p.add_argument("--iou",     type=float, default=0.45)
    p.add_argument("--device",  type=str,   default="cpu")
    p.add_argument("--track",   action="store_true")
    p.add_argument("--classes", type=int,   nargs="+", default=None)
    p.add_argument("--focal-length", type=float, default=800.0)
    p.add_argument("--alert-dist",   type=float, default=150.0)
    p.add_argument("--warn-dist",    type=float, default=300.0)
    p.add_argument("--calibrate",    action="store_true")
    p.add_argument("--known-dist",   type=float, default=100.0)
    p.add_argument("--known-width",  type=float, default=20.0)
    p.add_argument("--save",    type=str,   default=None)
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--summary-interval", type=float, default=5.0)
    return p.parse_args()


def run_calibration(cam, detector, args):
    print("\n[Calibration] Place an object of known size in the frame.")
    print(f"  Known distance : {args.known_dist} cm")
    print(f"  Known width    : {args.known_width} cm")
    print("  Press SPACE to capture, ESC to cancel.\n")
    while True:
        frame = cam.read()
        if frame is None:
            continue
        dets = detector.detect(frame)
        for d in dets:
            b = d.bbox
            cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{d.label}  px_w={b.width}", (b.x1, b.y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, "SPACE=capture  ESC=cancel", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("Calibration", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            print("[Calibration] Cancelled.")
            break
        if key == 32 and dets:
            best = max(dets, key=lambda d: d.bbox.area)
            fl = cam.calibrate_focal_length(args.known_dist, args.known_width, best.bbox.width)
            print(f"[Calibration] Done! focal_length_px = {fl:.2f}")
            print(f"  Re-run with: --focal-length {fl:.2f}")
            break
    cv2.destroyAllWindows()


def run_detection(cam, detector, brain, args):
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, args.fps, (args.width, args.height))
        print(f"[Main] Saving output to: {args.save}")
    print("\n[Main] Detection running — press Q to quit.\n")
    last_summary = time.time()
    while True:
        frame = cam.read()
        if frame is None:
            time.sleep(0.005)
            continue
        if args.track:
            detections = detector.detect_and_track(frame)
        else:
            detections = detector.detect(frame)
        detections = brain.process(detections, cam.config.focal_length_px)
        annotated = brain.annotate(frame, detections, fps=cam.fps)
        now = time.time()
        if now - last_summary >= args.summary_interval:
            snap = brain.snapshot(detections, cam.fps)
            print(snap.summary())
            last_summary = now
        if not args.no_display:
            cv2.imshow("Object Detection + Distance", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("[Main] Quit requested.")
                break
        if writer:
            writer.write(cv2.resize(annotated, (args.width, args.height)))
    if writer:
        writer.release()
    cv2.destroyAllWindows()


def main():
    args = parse_args()
    cam_cfg = CameraConfig(
        camera_index    = args.camera if not args.source else args.source,
        width           = args.width,
        height          = args.height,
        fps             = args.fps,
        focal_length_px = args.focal_length,
    )
    cam = Camera(cam_cfg)
    if not cam.start():
        print("[Main] ERROR: Failed to start camera. Exiting.")
        sys.exit(1)
    try:
        detector = Detector(model_name=args.model, confidence=args.conf,
                            iou=args.iou, device=args.device, classes=args.classes)
    except RuntimeError as e:
        print(f"[Main] ERROR: {e}")
        cam.stop()
        sys.exit(1)
    brain_cfg = BrainConfig(alert_distance_cm=args.alert_dist,
                            warning_distance_cm=args.warn_dist)
    brain = Brain(brain_cfg)
    try:
        if args.calibrate:
            run_calibration(cam, detector, args)
        else:
            run_detection(cam, detector, brain, args)
    except KeyboardInterrupt:
        print("\n[Main] Interrupted.")
    finally:
        cam.stop()
        print("[Main] Shutdown complete.")


if __name__ == "__main__":
    main()
