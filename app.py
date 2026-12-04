import re
import time
import io
import random
from collections import deque
from datetime import datetime

import serial
from flask import Flask, jsonify, send_file
from flask_cors import CORS
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

app = Flask(__name__)
CORS(app)

# ============================================================
# 1. SERIAL CONFIGURATION
# ============================================================
COM_PORT = "COM4"
BAUD_RATE = 9600
DEBUG_SERIAL = True

try:
    ser = serial.Serial(
        port=COM_PORT,
        baudrate=BAUD_RATE,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=0.05
    )
    print(f"[SERIAL] Connected to {COM_PORT} @ {BAUD_RATE} baud")
except Exception as e:
    print(f"[SERIAL WARNING] {e}. Running in simulation mode.")
    ser = None

# ============================================================
# 2. STATE & DATA LOGGING
# ============================================================
CHANNEL_ORDER = ["L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08"]
serial_buffer = ""
channels = {ch: 0.0 for ch in CHANNEL_ORDER}

read_timestamps = deque()
MAX_LOG_ROWS = 50000
data_log = deque(maxlen=MAX_LOG_ROWS)

CHANNEL_ALIAS_MAP = {
    "L01": "L01", "L02": "L02", "L03": "L03", "L04": "L04",
    "L05": "L05", "L06": "L06", "L07": "L07", "L08": "L08",
    "L1": "L01",  "L2": "L02",  "L3": "L03",  "L4": "L04",
    "L5": "L05",  "L6": "L06",  "L7": "L07",  "L8": "L08",

    "SG01": "L01", "SG02": "L02", "SG03": "L03", "SG04": "L04",
    "SG1": "L01",  "SG2": "L02",  "SG3": "L03",  "SG4": "L04",
    "S01": "L01",  "S02": "L02",  "S03": "L03",  "S04": "L04",
    "S1": "L01",   "S2": "L02",   "S3": "L03",   "S4": "L04",
    "STRAIN1": "L01", "STRAIN2": "L02", "STRAIN3": "L03", "STRAIN4": "L04",
    "STRAIN01": "L01", "STRAIN02": "L02", "STRAIN03": "L03", "STRAIN04": "L04",

    "LVDT1": "L05", "LVDT2": "L06", "LVDT3": "L07", "LVDT4": "L08",
    "LVDT01": "L05", "LVDT02": "L06", "LVDT03": "L07", "LVDT04": "L08",

    "CH1": "L01",  "CH2": "L02",  "CH3": "L03",  "CH4": "L04",
    "CH5": "L05",  "CH6": "L06",  "CH7": "L07",  "CH8": "L08",
    "CH01": "L01", "CH02": "L02", "CH03": "L03", "CH04": "L04",
    "CH05": "L05", "CH06": "L06", "CH07": "L07", "CH08": "L08",
}

ALL_ALIASES_REGEX = "|".join(
    sorted((re.escape(k) for k in CHANNEL_ALIAS_MAP.keys()), key=len, reverse=True)
)
LABELED_PATTERN = re.compile(
    rf"(?<![A-Za-z0-9_])({ALL_ALIASES_REGEX})(?![A-Za-z0-9_])\s*[:=]\s*([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE
)
DEFLECTION_PATTERN = re.compile(
    r"Deflection\s*[:=]\s*([+-]?\d+(?:\.\d+)?)\s*mm",
    re.IGNORECASE
)


def record_sample():
    """Record current channel snapshot and update readings-per-second window."""
    now = time.time()
    read_timestamps.append(now)
    while read_timestamps and (now - read_timestamps[0]) > 1.0:
        read_timestamps.popleft()

    data_log.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        **channels
    })


def parse_line(line):
    """Parse a single serial line and return True if any channel was matched."""
    clean = line.strip()
    if not clean:
        return False

    matched_any = False
    changed = []

    # 1. Check labeled channels (e.g. L01 = 12.3, SG1: 4.5, LVDT2=1.23)
    for label, val_str in LABELED_PATTERN.findall(clean):
        target_ch = CHANNEL_ALIAS_MAP.get(label.upper())
        if target_ch:
            val = float(val_str)
            if channels[target_ch] != val:
                channels[target_ch] = val
                changed.append(f"{target_ch}={val}")
            matched_any = True

    # 2. Check LVDT deflection lines (e.g. [LVDT LIVE] Deflection: 43.650 mm)
    for val_str in DEFLECTION_PATTERN.findall(clean):
        val = float(val_str)
        if channels["L07"] != val:
            channels["L07"] = val
            changed.append(f"L07={val}")
        matched_any = True

    # 3. Fallback: comma/space-separated 4 or 8 numbers on a line
    if not matched_any:
        nums = re.findall(r"[+-]?\d+(?:\.\d+)?", clean)
        if len(nums) in (4, 8):
            for idx, val_str in enumerate(nums[:8]):
                target_ch = CHANNEL_ORDER[idx]
                val = float(val_str)
                if channels[target_ch] != val:
                    channels[target_ch] = val
                    changed.append(f"{target_ch}={val}")
            matched_any = True

    if changed and DEBUG_SERIAL:
        print(f"[UPDATED] {', '.join(changed)}")

    return matched_any


def read_serial():
    """Read incoming serial lines and update channels, or simulate if disconnected."""
    global serial_buffer

    if ser and ser.is_open:
        try:
            waiting = ser.in_waiting
            if waiting > 0:
                chunk = ser.read(waiting).decode("ascii", errors="ignore")
                if chunk:
                    if DEBUG_SERIAL:
                        print(f"[RAW] {chunk!r}")
                    serial_buffer += chunk

            while "\n" in serial_buffer:
                raw_line, serial_buffer = serial_buffer.split("\n", 1)
                if parse_line(raw_line):
                    record_sample()

            if len(serial_buffer) > 4096:
                serial_buffer = serial_buffer[-2048:]
        except Exception as e:
            print(f"[SERIAL ERROR] {e}")
    else:
        for ch in ["L01", "L02", "L03", "L04"]:
            channels[ch] = round(random.uniform(-500.0, 500.0), 2)
        for ch in ["L05", "L06", "L07", "L08"]:
            channels[ch] = round(random.uniform(0.0, 50.0), 3)
        record_sample()


# ============================================================
# 3. API ENDPOINTS
# ============================================================
@app.route("/api/data", methods=["GET"])
def get_data():
    read_serial()
    now = time.time()
    while read_timestamps and (now - read_timestamps[0]) > 1.0:
        read_timestamps.popleft()

    return jsonify({
        "strain_gauges": {k: channels[k] for k in ["L01", "L02", "L03", "L04"]},
        "lvdts": {k: channels[k] for k in ["L05", "L06", "L07", "L08"]},
        "readings_per_sec": len(read_timestamps),
        "total_logged": len(data_log)
    })


@app.route("/api/clear", methods=["POST"])
def clear_log():
    data_log.clear()
    read_timestamps.clear()
    return jsonify({"status": "cleared"})


@app.route("/api/export", methods=["GET"])
def export_excel():
    wb = Workbook()
    ws = wb.active
    ws.title = "Sensor Readings"

    headers = [
        "Timestamp",
        "L01 (Strain)", "L02 (Strain)", "L03 (Strain)", "L04 (Strain)",
        "L05 (LVDT mm)", "L06 (LVDT mm)", "L07 (LVDT mm)", "L08 (LVDT mm)"
    ]
    ws.append(headers)

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font

    for row in list(data_log):
        ws.append([
            row["timestamp"],
            row["L01"], row["L02"], row["L03"], row["L04"],
            row["L05"], row["L06"], row["L07"], row["L08"]
        ])

    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        ws.column_dimensions[col[0].column_letter].width = max(max_len + 3, 14)

    output = io.BytesIO()
    wb.save(output)
    output.seek(0)

    filename = f"sensor_readings_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return send_file(
        output,
        as_attachment=True,
        download_name=filename,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


if __name__ == "__main__":
    print("Dashboard backend running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)