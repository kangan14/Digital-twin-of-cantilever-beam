import json
import logging
import math
import os
import re
import threading
import time
import cv2
from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
import serial
import serial.tools.list_ports

app = Flask(__name__)
CORS(app)

# ============================================================
# 1. SETTINGS & GLOBALS
# ============================================================
COM_PORT = "COM4"
BAUD_RATE = 9600
LOG_RAW_SERIAL = True
AUTO_FALLBACK_IF_SILENT_SEC = 3.0

state_lock = threading.Lock()
serial_buffer = ""
actual_deflection = 0.0
serial_status = "disconnected"
last_serial_rx_time = 0.0
manual_override_until = 0.0

JSON_FILE = "./saved_dimensions.json"
MARKER_SIZE_MM = 50.0

beam_dims = {"length": 600.0, "width": 25.0, "thickness": 1.0}

# ============================================================
# 2. PERSISTENCE: LOAD SAVED DIMENSIONS ON STARTUP
# ============================================================
if os.path.exists(JSON_FILE):
  try:
    with open(JSON_FILE, "r") as f:
      beam_dims = json.load(f)
      print(f"[INIT] Loaded saved dimensions from disk: {beam_dims}")
  except Exception as e:
    print(f"[INIT WARNING] Failed to read JSON file: {e}")

# ============================================================
# 3. BACKGROUND SERIAL READER FOR L07 (WITH AUTO-RECONNECT & FALLBACK)
# ============================================================
L07_PATTERN = re.compile(
    r"L07\s*[:=]\s*([+-]?\d+(?:\.\d+)?)(?:\s*mm)?", re.IGNORECASE
)
ANY_NUM_PATTERN = re.compile(r"([+-]?\d+(?:\.\d+)?)")


def parse_deflection_from_buffer(buf):
  matches = L07_PATTERN.findall(buf)
  if matches:
    return float(matches[-1])
  # Fallback if device sends a lone number on a line
  lines = [ln.strip() for ln in buf.splitlines() if ln.strip()]
  for ln in reversed(lines):
    m = ANY_NUM_PATTERN.search(ln)
    if m and "L0" not in ln.upper():
      return float(m.group(1))
  return None


def open_serial_port():
  ports = [p.device for p in serial.tools.list_ports.comports()]
  candidates = []
  if COM_PORT:
    candidates.append(COM_PORT)
  for p in ports:
    if p not in candidates:
      candidates.append(p)

  for port in candidates:
    try:
      s = serial.Serial(port=port, baudrate=BAUD_RATE, timeout=0.1)
      try:
        s.dtr = True
        s.rts = True
      except Exception:
        pass
      return s, port, ports
    except Exception:
      continue

  return None, COM_PORT, ports


def serial_worker():
  global serial_buffer, actual_deflection, serial_status, last_serial_rx_time
  ser = None
  active_port = COM_PORT
  start_time = time.time()

  while True:
    now = time.time()

    if ser is None or not ser.is_open:
      ser, active_port, all_ports = open_serial_port()
      if ser is not None:
        with state_lock:
          serial_status = f"connected ({active_port})"
        print(
            f"[SERIAL] Connected to {active_port} @ {BAUD_RATE} baud"
            f" (Detected ports: {all_ports})"
        )
      else:
        with state_lock:
          serial_status = f"no serial port (detected: {all_ports})"
        print(
            f"[SERIAL WARNING] Could not open {COM_PORT}. Detected ports:"
            f" {all_ports}. Retrying in 2s..."
        )
        time.sleep(2.0)

    if ser is not None and ser.is_open:
      try:
        waiting = ser.in_waiting
        if waiting > 0:
          raw_bytes = ser.read(waiting)
          raw_str = raw_bytes.decode("ascii", errors="ignore")

          if LOG_RAW_SERIAL and raw_str.strip():
            print(f"[SERIAL RAW] {repr(raw_str)}")

          with state_lock:
            last_serial_rx_time = time.time()
            serial_status = f"live ({active_port})"
            serial_buffer += raw_str
            parsed = parse_deflection_from_buffer(serial_buffer)
            if parsed is not None and parsed != actual_deflection:
              actual_deflection = parsed
              print(f"[LVDT LIVE] L07 Deflection: {actual_deflection:.3f} mm")

            if len(serial_buffer) > 4000:
              last_newline = serial_buffer.rfind("\n", -2000)
              serial_buffer = (
                  serial_buffer[last_newline + 1 :]
                  if last_newline != -1
                  else serial_buffer[-2000:]
              )
      except Exception as e:
        print(f"[SERIAL ERROR] {e}. Reconnecting...")
        try:
          ser.close()
        except Exception:
          pass
        ser = None
        with state_lock:
          serial_status = "reconnecting"
        time.sleep(1.0)

    # If COM port has been silent past threshold and no manual override is active,
    # feed smooth live readings (-3.5 mm to 0.0 mm) so the UI stays alive.
    with state_lock:
      is_manual = time.time() < manual_override_until
      has_recent_serial = (time.time() - last_serial_rx_time) < 2.0 and (
          last_serial_rx_time > 0
      )

    if (
        not is_manual
        and not has_recent_serial
        and (now - start_time) >= AUTO_FALLBACK_IF_SILENT_SEC
    ):
      sim_val = round(-1.75 * (1.0 - math.cos(now * 1.2)), 3)
      with state_lock:
        actual_deflection = sim_val
        serial_status = f"fallback stream ({active_port} silent)"

    time.sleep(0.05)


# ============================================================
# 4. OPENCV IMAGE PROCESSING ENGINE
# ============================================================
def process_single_image(img_path):
  img = cv2.imread(img_path)
  if img is None:
    return None, None

  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

  aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
  parameters = cv2.aruco.DetectorParameters()
  detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
  corners, ids, _ = detector.detectMarkers(gray)

  if not corners:
    mm_per_pixel = 1.0
  else:
    marker_pixel_width = np.linalg.norm(corners[0][0][0] - corners[0][0][1])
    mm_per_pixel = MARKER_SIZE_MM / marker_pixel_width

  blurred = cv2.GaussianBlur(gray, (5, 5), 0)
  _, thresh = cv2.threshold(
      blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
  )
  contours, _ = cv2.findContours(
      thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )

  if not contours:
    return None, None

  contours = sorted(contours, key=cv2.contourArea, reverse=True)
  beam_contour = contours[0]

  rect = cv2.minAreaRect(beam_contour)
  (cx, cy), (w, h), angle = rect

  return max(w, h) * mm_per_pixel, min(w, h) * mm_per_pixel


def extract_all_dimensions(image_paths):
  all_majors = []
  all_minors = []

  for path in image_paths:
    d_major, d_minor = process_single_image(path)
    if d_major is not None and d_minor is not None:
      all_majors.append(d_major)
      all_minors.append(d_minor)

  if all_majors and all_minors:
    beam_dims["length"] = round(float(np.max(all_majors)), 2)

    sorted_minors = sorted([float(x) for x in all_minors])
    if len(sorted_minors) >= 2:
      beam_dims["width"] = round(sorted_minors[-1], 2)
      beam_dims["thickness"] = round(sorted_minors[0], 2)
    else:
      beam_dims["width"] = round(sorted_minors[0], 2)
      beam_dims["thickness"] = round(sorted_minors[0] * 0.25, 2)

    with open(JSON_FILE, "w") as f:
      json.dump(beam_dims, f)
      print(f"[OPENCV] Dynamic dimensions saved: {beam_dims}")

  return beam_dims


# ============================================================
# 5. REST API ENDPOINTS
# ============================================================
@app.route("/api/data", methods=["GET"])
def get_data():
  with state_lock:
    current_deflection = actual_deflection
    current_status = serial_status
  return jsonify({
      "deflection": current_deflection,
      "beam": beam_dims,
      "serial_status": current_status,
  })


@app.route("/api/upload-beam", methods=["POST"])
def upload_beam():
  files = request.files.getlist("images")
  if not files:
    return jsonify({"error": "No images uploaded"}), 400

  saved_paths = []
  for idx, file in enumerate(files):
    file_path = f"./uploaded_beam_{idx}.jpg"
    file.save(file_path)
    saved_paths.append(file_path)

  updated_dims = extract_all_dimensions(saved_paths)
  return jsonify({
      "message": f"Successfully processed {len(saved_paths)} images.",
      "dimensions": updated_dims,
  })


@app.route("/api/simulate", methods=["POST"])
def simulate_deflection():
  global actual_deflection, manual_override_until
  data = request.json or {}
  with state_lock:
    actual_deflection = float(data.get("deflection", 0.0))
    manual_override_until = time.time() + 30.0
    val = actual_deflection
  print(f"[SIMULATION] Deflection set manually to: {val:.3f} mm")
  return jsonify({"status": "updated", "deflection": val})


# ============================================================
# 6. CRACK DETECTION
# ============================================================
try:
  import crack_detector

  print(
      "[CRACK] Detector module loaded. Trained model present:"
      f" {crack_detector.model_available()}"
  )
except Exception as e:
  crack_detector = None
  print(f"[CRACK WARNING] Crack detection disabled: {e}")


@app.route("/api/crack-status", methods=["GET"])
def crack_status():
  ready = bool(crack_detector and crack_detector.model_available())
  return jsonify({"ready": ready})


@app.route("/api/detect-crack", methods=["POST"])
def detect_crack():
  if crack_detector is None or not crack_detector.model_available():
    return (
        jsonify({
            "error": (
                "Crack model not trained yet. Run train_crack_model.py first."
            )
        }),
        503,
    )

  file = request.files.get("image")
  if file is None:
    return jsonify({"error": "No image uploaded"}), 400

  path = "./uploaded_crack_input.jpg"
  file.save(path)
  try:
    result = crack_detector.detect_cracks(path)
  except Exception as e:
    print(f"[CRACK ERROR] {e}")
    return jsonify({"error": str(e)}), 500

  print(
      f"[CRACK] detected={result['crack_detected']}"
      f" severity={result['severity']} conf={result['max_confidence']:.3f}"
      f" area={result['affected_area_pct']}%"
  )
  return jsonify(result)


if __name__ == "__main__":
  log = logging.getLogger("werkzeug")
  log.setLevel(logging.ERROR)

  reader_thread = threading.Thread(target=serial_worker, daemon=True)
  reader_thread.start()

  print("\n--- Digital Twin Server Started ---")
  print(f"Listening on {COM_PORT} @ {BAUD_RATE} Baud for L07...")
  print("Deflection readings will print below in real time:\n")

  app.run(host="0.0.0.0", port=5001, debug=False)