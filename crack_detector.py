"""
crack_detector.py

Loads the trained model (crack_model.keras) and:
  1. splits a beam photo or live video frame into overlapping 227x227 tiles,
  2. classifies every tile (crack / no crack),
  3. merges flagged tiles into regions, draws boxes + a crack-pixel overlay,
  4. returns a JSON-friendly summary + the annotated image (base64 JPEG).
"""
import base64
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "crack_model.keras")
META_PATH = os.path.join(HERE, "crack_model_meta.json")

TILE = 227                 # native size of the training patches
STRIDE = TILE // 2         # 50 % overlap
MAX_SIDE = 2000            # big phone photos are downscaled to this (keeps inference fast)
THRESHOLD = 0.5            # P(crack) above this => tile flagged
MAX_TILES = 1500           # hard safety limit

_model = None
_img_size = 128


def model_available():
    return os.path.exists(MODEL_PATH)


def _load():
    global _model, _img_size
    if _model is None:
        if not model_available():
            raise FileNotFoundError(
                "crack_model.keras not found. Run train_crack_model.py first.")
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
        if os.path.exists(META_PATH):
            with open(META_PATH) as f:
                _img_size = int(json.load(f).get("img_size", 128))
        print(f"[CRACK] Model loaded ({_img_size}px input)")
    return _model


def _tile_positions(length, stride=STRIDE):
    if length <= TILE:
        return [0]
    pos = list(range(0, length - TILE + 1, stride))
    if pos[-1] != length - TILE:
        pos.append(length - TILE)
    return pos


def _severity(affected_pct, max_conf, detected):
    if not detected:
        return "NONE"
    if affected_pct < 3:
        return "MINOR"
    if affected_pct < 12:
        return "MODERATE"
    return "SEVERE"


def _crack_pixel_mask(gray_tile):
    """Thin dark-line extraction inside a flagged tile (visual marking only)."""
    blur = cv2.GaussianBlur(gray_tile, (3, 3), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # keep only elongated, crack-like components (drops surface pores / speckle)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= 60 and max(w, h) >= 30 and area / float(w * h) < 0.45:
            keep[labels == i] = 255
    return keep


def detect_cracks_frame(
    frame,
    max_side=MAX_SIDE,
    stride=STRIDE,
    max_tiles=MAX_TILES,
    encode_jpeg=True,
):
    """
    Analyze a BGR numpy image/frame.

    Returns dict:
      crack_detected, severity, max_confidence, flagged_tiles, total_tiles,
      affected_area_pct, boxes[[x,y,w,h]...] (in input frame pixels),
      image_size [w,h], annotated_frame (BGR ndarray),
      and annotated_image (base64 jpg if encode_jpeg=True).
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        raise ValueError("Could not read image frame")

    model = _load()
    orig_h, orig_w = frame.shape[:2]

    # downscale large images/frames
    scale = 1.0
    img = frame
    if max(orig_h, orig_w) > max_side:
        scale = max_side / max(orig_h, orig_w)
        img = cv2.resize(
            frame,
            (int(orig_w * scale), int(orig_h * scale)),
            interpolation=cv2.INTER_AREA,
        )

    # pad small images/frames up to one tile
    h, w = img.shape[:2]
    pad_h, pad_w = max(0, TILE - h), max(0, TILE - w)
    work = (
        cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        if (pad_h or pad_w)
        else img.copy()
    )
    H, W = work.shape[:2]

    ys, xs = _tile_positions(H, stride=stride), _tile_positions(W, stride=stride)
    coords = [(x, y) for y in ys for x in xs]
    if len(coords) > max_tiles:
        step = int(np.ceil(len(coords) / max_tiles))
        coords = coords[::step]

    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
    batch = np.stack([
        cv2.resize(
            rgb[y:y + TILE, x:x + TILE],
            (_img_size, _img_size),
            interpolation=cv2.INTER_AREA,
        )
        for x, y in coords
    ]).astype("float32")
    probs = model.predict(batch, batch_size=64, verbose=0).ravel()

    # accumulate: each pixel keeps the highest tile probability covering it
    heat = np.zeros((H, W), np.float32)
    for (x, y), p in zip(coords, probs):
        region = heat[y:y + TILE, x:x + TILE]
        np.maximum(region, p, out=region)

    flagged = probs >= THRESHOLD
    flagged_count = int(flagged.sum())
    detected = flagged_count > 0
    flagged_mask = (heat >= THRESHOLD).astype(np.uint8)[:h, :w]
    affected_pct = float(flagged_mask.mean() * 100.0)

    # ---------- draw ----------
    annotated = img.copy()
    boxes_out = []
    if detected:
        tint = annotated.copy()
        tint[flagged_mask == 1] = (0, 0, 255)
        annotated = cv2.addWeighted(tint, 0.18, annotated, 0.82, 0)

        # crack pixels inside flagged areas
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        crack_px = _crack_pixel_mask(gray)
        crack_px[flagged_mask == 0] = 0
        annotated[crack_px > 0] = (0, 255, 255)

        contours, _ = cv2.findContours(
            flagged_mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for i, c in enumerate(
            sorted(contours, key=cv2.contourArea, reverse=True), 1
        ):
            x, y, bw, bh = cv2.boundingRect(c)
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 0, 255), 3)
            cv2.putText(
                annotated,
                f"CRACK {i}",
                (x + 4, max(22, y + 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            inv = 1.0 / scale
            boxes_out.append([int(x * inv), int(y * inv), int(bw * inv), int(bh * inv)])

    max_conf = float(probs.max()) if len(probs) else 0.0
    label = "CRACK DETECTED" if detected else "NO CRACK"
    banner_col = (0, 0, 255) if detected else (0, 160, 0)
    cv2.rectangle(annotated, (0, 0), (min(annotated.shape[1], 420), 36), banner_col, -1)
    cv2.putText(
        annotated,
        f"{label}  ({max_conf * 100:.1f}%)",
        (8, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    result = {
        "crack_detected": bool(detected),
        "severity": _severity(affected_pct, max_conf, detected),
        "max_confidence": round(max_conf, 4),
        "flagged_tiles": flagged_count,
        "total_tiles": int(len(coords)),
        "affected_area_pct": round(affected_pct, 2),
        "boxes": boxes_out,
        "image_size": [orig_w, orig_h],
        "annotated_frame": annotated,
    }

    if encode_jpeg:
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            b64 = base64.b64encode(buf).decode("ascii")
            result["annotated_image"] = "data:image/jpeg;base64," + b64

    return result


def detect_cracks(image_path):
    """
    Returns dict:
      crack_detected, severity, max_confidence, flagged_tiles, total_tiles,
      affected_area_pct, boxes[[x,y,w,h]...] (in ORIGINAL image pixels),
      annotated_image (base64 jpg), image_size [w,h]
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read image")
    result = detect_cracks_frame(img, encode_jpeg=True)
    result.pop("annotated_frame", None)
    return result