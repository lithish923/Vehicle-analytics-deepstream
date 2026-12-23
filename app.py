import cv2
import time
import pandas as pd
from datetime import datetime, date
import os
import numpy as np
from flask import Flask, render_template, jsonify, request, send_from_directory, Response
from dateutil import parser as dateutil_parser
import threading

from src import config

# ==============================================================================
# --- CONFIGURATION ---
# ==============================================================================
SNAPSHOT_BASE_DIR = config.SAVED_FRAME_DIR
CSV_FILES_TO_MONITOR = [
    (config.IN_CSV_LOG_FILE, "in"),
    (config.OUT_CSV_LOG_FILE, "out")
]
RTSP_STREAMS = {k: v for k, v in config.RTSP_STREAMS.items() if v}
TARGET_LIVE_FPS = config.TARGET_LIVE_FPS

# ==============================================================================
# --- FLASK WEB APPLICATION SETUP ---
# ==============================================================================
app = Flask(__name__)
stream_managers = {}

# ==============================================================================
# --- TIMESTAMP PARSER ---
# ==============================================================================
def parse_timestamp_flexible(ts_string):
    try:
        return dateutil_parser.parse(ts_string)
    except Exception:
        # Return None if parsing fails, will be handled downstream
        return None

# ==============================================================================
# --- UNIFIED STREAM MANAGER (for live video feeds) ---
# ==============================================================================
class StreamManager:
    def __init__(self, source_id, rtsp_url):
        self.source_id = source_id
        self.rtsp_url = rtsp_url
        self.latest_frame = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._reader_thread, daemon=True)
        self.placeholder_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(self.placeholder_frame, f'Connecting to Gate {self.source_id}...', (120, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    def _reader_thread(self):
        print(f"✅ Starting unified stream reader thread for Source {self.source_id}...")
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = None
        while not self.stop_event.is_set():
            try:
                if cap is None or not cap.isOpened():
                    cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if not cap.isOpened():
                        print(f"❌ Failed to open stream for source {self.source_id}. Retrying in 5s...")
                        time.sleep(5)
                        continue
                ret, frame = cap.read()
                if ret:
                    self.latest_frame = frame
                else:
                    if cap: cap.release()
                    cap = None
                    time.sleep(1)
                time.sleep(0.01)
            except Exception as e:
                print(f"💥 Error in stream reader for source {self.source_id}: {e}")
                if cap: cap.release()
                cap = None
                time.sleep(5)
        if cap: cap.release()
        print(f"🛑 Unified stream reader thread for Source {self.source_id} stopped.")

    def start(self): self.thread.start()
    def stop(self):
        self.stop_event.set()
        self.thread.join()
    
    def get_jpeg_frame(self):
        frame_to_encode = self.latest_frame if self.latest_frame is not None else self.placeholder_frame
        ret, buffer = cv2.imencode('.jpg', frame_to_encode, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buffer.tobytes() if ret else None

# ==============================================================================
# --- SNAPSHOT LOGIC REMOVED ---
# The run_snapshot_monitor function and its related logic have been deleted
# as per your request. The application will now only read from the CSV.
# ==============================================================================


# ==============================================================================
# --- FLASK ROUTES ---
# ==============================================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/data')
def get_data():
    date_str = request.args.get('date', date.today().strftime('%Y-%m-%d'))
    try:
        selected_date = datetime.strptime(date_str, '%Y-%m-%d').date()
    except ValueError:
        selected_date = date.today()

    all_records = []
    for csv_path, direction in CSV_FILES_TO_MONITOR:
        if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0: continue
        try:
            # Explicitly define dtypes to prevent pandas from auto-parsing numbers
            df = pd.read_csv(csv_path, dtype={'Timestamp': str, 'Object ID': str})
            if df.empty: continue
            df.columns = df.columns.str.strip()
            # Ensure the img_path column exists
            if 'img_path' not in df.columns:
                print(f"[WARNING] 'img_path' column not found in {csv_path}. Skipping.")
                continue
            df['direction'] = direction
            all_records.append(df)
        except Exception as e: 
            print(f"Error reading {csv_path}: {e}")

    no_data_response = jsonify({"counts_by_direction": {}, "gate_directional_counts": {}, "records": []})
    if not all_records: return no_data_response

    combined_df = pd.concat(all_records, ignore_index=True)
    combined_df['Timestamp_dt'] = combined_df['Timestamp'].apply(parse_timestamp_flexible)
    combined_df.dropna(subset=['Timestamp_dt'], inplace=True)

    filtered_df = combined_df[combined_df['Timestamp_dt'].dt.date == selected_date].copy()
    if filtered_df.empty: return no_data_response

    direction_counts_series = filtered_df.groupby(['direction', 'Class']).size()
    counts_by_direction = direction_counts_series.unstack(level='Class').fillna(0).astype(int).to_dict('index')

    granular_counts_series = filtered_df.groupby(['Source Index', 'direction', 'Class']).size()
    gate_directional_counts = {
        level: granular_counts_series.xs(level).unstack().fillna(0).astype(int).to_dict('index')
        for level in granular_counts_series.index.levels[0]
    }

    # --- MODIFIED ---
    # Use the 'img_path' from the CSV directly. No need to construct it.
    # We rename it to 'snapshot_path' to match what the frontend expects.
    filtered_df['snapshot_path'] = filtered_df['img_path']
    
    # Use the original string timestamp for display
    filtered_df['Timestamp_str'] = filtered_df['Timestamp_dt'].dt.strftime('%Y-%m-%d %H:%M:%S')
    
    # Define columns to keep for the final output
    final_columns = ['Timestamp_str', 'Class', 'direction', 'Source Index', 'Object ID', 'snapshot_path']
    records_df = filtered_df[final_columns].copy()

    # Rename Timestamp_str to Timestamp for the frontend
    records_df.rename(columns={'Timestamp_str': 'Timestamp'}, inplace=True)

    records_df.drop_duplicates(inplace=True)
    records = records_df.to_dict('records')
    records.sort(key=lambda x: x['Timestamp'], reverse=True)
    
    return jsonify({
        "counts_by_direction": counts_by_direction,
        "gate_directional_counts": gate_directional_counts,
        "records": records
    })

# --- MODIFIED ---
# Serve snapshots for both current (data/snapshots/...) and legacy (vehicle_snapshots/...) paths.
@app.route('/data/snapshots/<path:filename>')
@app.route('/vehicle_snapshots/<path:filename>')
def serve_snapshot(filename):
    return send_from_directory(SNAPSHOT_BASE_DIR, filename)

def generate_video_feed(source_id_str):
    source_id = int(source_id_str)
    manager = stream_managers.get(source_id)
    if not manager:
        print(f"❌ Invalid source_id for live feed: {source_id}")
        return
    
    print(f"✅ Client connected to live stream for Source {source_id}.")
    try:
        while True:
            frame_bytes = manager.get_jpeg_frame()
            if frame_bytes:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(1 / TARGET_LIVE_FPS)
    except GeneratorExit:
        print(f"🔌 Client disconnected from live stream for Source {source_id}.")

@app.route('/video_feed/<source_id>')
def video_feed(source_id):
    return Response(generate_video_feed(int(source_id)),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    if os.environ.get('WERKZEUG_RUN_MAIN') or not app.debug:
        try:
            for source_id, rtsp_url in RTSP_STREAMS.items():
                manager = StreamManager(source_id, rtsp_url)
                manager.start()
                stream_managers[source_id] = manager

            # --- REMOVED --- The snapshot_thread is no longer needed
            # snapshot_thread = threading.Thread(target=run_snapshot_monitor, args=(stream_managers,), daemon=True)
            # snapshot_thread.start()

            print("[INFO] All background services started. Initializing Flask server.")
            time.sleep(2)

        except Exception as e:
            print(f"[FATAL] Failed to start background services: {e}")

    try:
        app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=True, use_reloader=False)

    finally:
        print("\n[INFO] Application shutting down. Stopping all stream managers.")
        for manager in stream_managers.values():
            if manager.thread.is_alive():
                manager.stop()