# Real-Time 3D Solid Beam Digital Twin

A full-stack Structural Health Monitoring (SHM) and Digital Twin prototype for cantilever beam deflection tracking, dynamic dimension extraction, and deep learning surface crack detection.

## Key Features
- **Live LVDT & Strain Telemetry:** Reads sensor data over serial (`COM4` @ `9600` baud) with automatic reconnection and live telemetry visualization (`dashboard.html`) including pause/resume, log clearing, and Excel export.
- **3D Cantilever Beam Digital Twin (`index.html` + `backend.py`):** Renders real-time beam deflection in Three.js with clamped bending and a Jet color scale (`-5.000 mm` max legend).
- **Dynamic Dimension Extraction:** Uses OpenCV and ArUco marker calibration to compute beam dimensions (`length`, `width`, `thickness`) and persist them in `saved_dimensions.json`.
- **Deep Learning Crack Detection (`crack_detector.py` + `train_crack_model.py`):** Uses a trained Keras model (`crack_model.keras` and `crack_model_meta.json`) to detect cracks and report severity, confidence, and affected area.

## Project Files
- `backend.py` & `app.py`: Flask backend APIs and serial/vision/crack integration.
- `digital_twin.py`: Digital twin logic and supporting routines.
- `index.html`: 3D beam visualization and monitoring interface.
- `dashboard.html`: Strain gauge (`L01`–`L04`) and LVDT (`L05`–`L08`) telemetry dashboard.
- `crack_detector.py`, `train_crack_model.py`, `crack_model.keras`, `crack_model_meta.json`: Crack detection pipeline and trained model artifacts.
- `saved_dimensions.json`: Persisted beam dimensions.

## Note on Dataset
The training dataset used for crack model development is kept locally and excluded from this repository.
