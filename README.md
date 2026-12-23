# DeepStream Vehicle Analytics

Real-time multi-camera vehicle detection, tracking, directional line-crossing counting, and live web analytics dashboard built with **NVIDIA DeepStream**, **TensorRT**, **NvDCF Tracker**, and **Flask**.

## Features

- **Multi-Stream DeepStream Pipeline (`main.py`)**: Ingests multiple RTSP streams or video files simultaneously using `nvstreammux`, runs TensorRT/ONNX object detection via `nvinfer`, tracks objects with `nvtracker` (NvDCF), and renders on-screen counts and crossing lines via `nvdsosd`.
- **Directional IN/OUT Counting (`src/analytics_module.py`)**: Tracks `car`, `motorcycle`, `bus`, and `truck` classes across per-camera virtual IN/OUT lines and ROI polygons.
- **Snapshot Capture & CSV Logging**: Automatically crops and saves vehicle bounding-box snapshots (`data/snapshots/`) and logs events to `data/logs/vehicle_count_in.csv` and `data/logs/vehicle_count_out.csv`.
- **Live Web Dashboard (`app.py`)**: Dark-themed Flask + Tailwind dashboard displaying total and per-gate IN/OUT counts by vehicle class, live MJPEG RTSP streams, date filtering, and a detection log with snapshot modal previews.
- **Interactive Line Calibration (`tools/roi_selector.py`)**: GUI tool to click and export IN/OUT crossing line coordinates from a live RTSP stream or sample video.

## Project Structure

```text
.
├── main.py                      # DeepStream vehicle counting pipeline entrypoint
├── app.py                       # Flask analytics & live-stream dashboard
├── requirements.txt             # Python dependencies for dashboard & utilities
├── .env.example                 # Environment variable template (RTSP URLs, ports)
├── configs/                     # DeepStream, tracker, analytics & label configs
│   ├── config_infer_primary.txt
│   ├── config_nvdsanalytics.txt
│   ├── config_tracker_NvDCF_perf.yml
│   ├── dsnvanalytics_tracker_config.txt
│   └── labels.txt
├── src/                         # Core pipeline & analytics modules
│   ├── config.py                # Paths, line configs, ROI & env configuration
│   ├── pipeline_builder.py      # GStreamer / DeepStream pipeline assembly
│   ├── analytics_module.py      # Line-crossing logic, OSD drawing & CSV logging
│   └── common/                  # NVIDIA DeepStream helper utilities
├── tools/
│   └── roi_selector.py          # Interactive IN/OUT line coordinate selector
├── templates/
│   └── index.html               # Dashboard UI
├── models/                      # Place ONNX model, TensorRT .engine & custom .so parser here
└── data/                        # Runtime logs, snapshots, and sample videos (gitignored)
    ├── logs/
    ├── snapshots/
    └── samples/
```

## Prerequisites

- **Hardware**: NVIDIA GPU (dGPU or Jetson) with CUDA & TensorRT
- **DeepStream SDK**: NVIDIA DeepStream (with `pyds` and `PyGObject` / `gi` GStreamer bindings)
- **Python**: 3.10+

## Setup

1. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Place model artifacts in `models/`**:
   - Place your ONNX detector weights and custom DeepStream bounding-box parser `.so` library in `models/`, and verify the filenames in `configs/config_infer_primary.txt`.
   - TensorRT `.engine` files will be generated automatically on first run or can be placed in `models/`.

3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` with your RTSP camera stream URLs and desired Flask port.

4. **Configure IN/OUT lines**:
   Use the interactive calibration tool to pick 4 points (2 for IN, 2 for OUT):
   ```bash
   python3 tools/roi_selector.py
   ```
   Update `LINE_CONFIGS` in `src/config.py` (and optionally `configs/config_nvdsanalytics.txt`) with the printed coordinates.

## Usage

### 1. Run the DeepStream Counting Pipeline

Pass one or more `file://` or `rtsp://` URIs:

```bash
python3 main.py file:///absolute/path/to/data/samples/footage.mp4
```

Or with multiple RTSP cameras:

```bash
python3 main.py rtsp://<camera-1-url> rtsp://<camera-2-url>
```

### 2. Run the Web Dashboard

```bash
python3 app.py
```

Open `http://localhost:5002` in your browser to view daily counts, per-gate statistics, live camera feeds, and detection snapshots.
