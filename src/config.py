"""Central configuration for the DeepStream vehicle counting pipeline and dashboard."""

import os
from pathlib import Path


def load_env_file(env_path: str = ".env") -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    path = Path(env_path)
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file()

# Vehicle classes to count (COCO class IDs)
vehicle_labels = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Per-source IN/OUT line configurations (1920x1080 coordinate space)
LINE_CONFIGS = {
    0: {
        "in_line": [(729, 370), (1663, 530)],
        "out_line": [(579, 431), (1670, 653)],
    },
    1: {
        "in_line": [(896, 165), (1326, 168)],
        "out_line": [(748, 211), (1337, 258)],
    },
}

ROI_POLYGON = [(0, 0), (1920, 0), (1920, 1080), (0, 1080)]

# Snapshot capture settings ("IN", "OUT", "BOTH", or "NONE")
SAVED_FRAME_DIR = os.path.join("data", "snapshots")
FRAME_SAVE_TRIGGER = "BOTH"

# DeepStream pipeline constants
MAX_DISPLAY_LEN = 64
PGIE_CLASS_ID_PERSON = 2
MUXER_OUTPUT_WIDTH = 1920
MUXER_OUTPUT_HEIGHT = 1080
MUXER_BATCH_TIMEOUT_USEC = 33000
TILED_OUTPUT_WIDTH = 1280
TILED_OUTPUT_HEIGHT = 720
GST_CAPS_FEATURES_NVMM = "memory:NVMM"
OSD_PROCESS_MODE = 0
OSD_DISPLAY_TEXT = 1

# Logging and DeepStream config file paths
IN_CSV_LOG_FILE = os.path.join("data", "logs", "vehicle_count_in.csv")
OUT_CSV_LOG_FILE = os.path.join("data", "logs", "vehicle_count_out.csv")
NVDSANALYTICS_CONFIG_FILE = os.path.join("configs", "config_nvdsanalytics.txt")
PGIE_CONFIG_FILE = os.path.join("configs", "config_infer_primary.txt")
TRACKER_CONFIG_FILE = os.path.join("configs", "dsnvanalytics_tracker_config.txt")

# Dashboard and RTSP stream configuration (loaded from .env / environment)
RTSP_STREAMS = {
    1: os.getenv("RTSP_STREAM_1", ""),
    2: os.getenv("RTSP_STREAM_2", ""),
}
ROI_VIDEO_SOURCE = os.getenv("ROI_VIDEO_SOURCE", os.path.join("data", "samples", "footage.mp4"))
FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5002"))
TARGET_LIVE_FPS = int(os.getenv("TARGET_LIVE_FPS", "20"))
