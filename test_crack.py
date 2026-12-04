"""
test_crack.py - test crack_detector.py without running backend.py

Put this file next to crack_detector.py and crack_model.keras.

Usage:
  python test_crack.py image  photo.jpg          # analyse one photo, save + show result
  python test_crack.py webcam [cam_index]      # live real-time crack view (default cam 1) | S = save snapshot | Q = quit
  python test_crack.py dataset ../kaggledataset  # sanity check on 20 Positive + 20 Negative images
"""
import base64
import os
import random
import sys
import time

import cv2
import numpy as np

import crack_detector


def save_and_show(result, out_path="test_result.jpg", show=True):
    b64 = result["annotated_image"].split(",", 1)[1]
    img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
    cv2.imwrite(out_path, img)
    print(f"Saved annotated image -> {out_path}")
    if show:
        cv2.imshow("Result (press any key to close)", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def print_summary(result):
    print("-" * 40)
    print("Crack detected :", result["crack_detected"])
    print("Severity       :", result["severity"])
    print("Max confidence :", f"{result['max_confidence'] * 100:.1f}%")
    print("Flagged tiles  :", f"{result['flagged_tiles']} / {result['total_tiles']}")
    print("Affected area  :", f"{result['affected_area_pct']}%")
    print("Boxes (x,y,w,h):", result["boxes"])
    print("-" * 40)


def test_image(path):
    if not os.path.exists(path):
        raise SystemExit(f"Image not found: {path}")
    result = crack_detector.detect_cracks(path)
    print_summary(result)
    save_and_show(result)


def _open_4k_usb_camera(cam_index):
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        cap.release()
        return None

    # Request 4K capture; detect_cracks_frame still downscales via max_side for fast inference
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    return cap


def test_webcam(cam_index=1):
    cap = _open_4k_usb_camera(cam_index)
    if cap is None:
        raise SystemExit(f"Cannot open external webcam at index {cam_index}. Try 0, 1, or 2.")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"External camera {cam_index} opened ({actual_w}x{actual_h}) | S = save snapshot | Q = quit")

    prev_time = time.time()
    fps = 0.0
    last_result = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = crack_detector.detect_cracks_frame(
            frame,
            max_side=960,
            stride=crack_detector.TILE,
            max_tiles=250,
            encode_jpeg=False,
        )
        last_result = result
        display = result["annotated_frame"]

        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

        cv2.putText(
            display,
            f"Cam {cam_index} ({actual_w}x{actual_h}) | FPS: {fps:.1f}  |  S: Save  Q: Quit",
            (10, display.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Real-Time Crack Detection", display)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s") and last_result is not None:
            cv2.imwrite("webcam_capture.jpg", frame)
            cv2.imwrite("webcam_result.jpg", last_result["annotated_frame"])
            print_summary(last_result)
            print("Saved snapshot -> webcam_capture.jpg and webcam_result.jpg")

    cap.release()
    cv2.destroyAllWindows()


def test_dataset(folder, n=20):
    correct = total = 0
    for cls, expected in (("Positive", True), ("Negative", False)):
        d = os.path.join(folder, cls)
        if not os.path.isdir(d):
            raise SystemExit(f"Folder not found: {d}")
        files = [f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(files)
        hits = 0
        for f in files[:n]:
            r = crack_detector.detect_cracks(os.path.join(d, f))
            hits += int(r["crack_detected"] == expected)
        print(f"{cls}: {hits}/{min(n, len(files))} correct")
        correct += hits
        total += min(n, len(files))
    print(f"Overall: {correct}/{total} = {100 * correct / max(total, 1):.1f}%")


if __name__ == "__main__":
    if not crack_detector.model_available():
        raise SystemExit("crack_model.keras not found next to this script. Train first.")
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mode = sys.argv[1].lower()
    if mode == "image" and len(sys.argv) >= 3:
        test_image(sys.argv[2])
    elif mode == "webcam":
        cam_idx = int(sys.argv[2]) if len(sys.argv) >= 3 else 1
        test_webcam(cam_idx)
    elif mode == "dataset" and len(sys.argv) >= 3:
        test_dataset(sys.argv[2])
    else:
        raise SystemExit(__doc__)