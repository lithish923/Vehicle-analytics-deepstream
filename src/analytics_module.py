# analytics_module.py

import pyds
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst
import time
import os
import csv
import json
from collections import defaultdict

# --- NEW IMPORTS for frame saving ---
import cv2
import numpy as np
import platform
# ------------------------------------

# Import configurations
from src import config
from src.config import vehicle_labels

# Module-level state variables
vehicle_in_counts = {}
vehicle_out_counts = {}
track_history = defaultdict(lambda: defaultdict(list))
crossed_ids = defaultdict(set)


# --- New helper function to check if running on aarch64 (Jetson) ---
def is_aarch64():
    """Check if the platform is aarch64."""
    return platform.machine() == "aarch64"


# --- MODIFIED FUNCTION to crop and save the bounding box region ---
def save_crossing_frame(gst_buffer, frame_meta, obj_meta, direction):
    """
    Extracts the full frame, crops the bounding box region, and saves the cropped image.

    Args:
        gst_buffer: The GStreamer buffer containing the frame data.
        frame_meta: The metadata for the current frame.
        obj_meta: The metadata for the specific object that crossed the line.
        direction (str): The direction of crossing ("IN" or "OUT").
    """
    try:
        stream_index = frame_meta.pad_index
        frame_number = frame_meta.frame_num
        object_id = obj_meta.object_id
        class_id = obj_meta.class_id
        vehicle_label = config.vehicle_labels.get(class_id, "unknown")
        current_time_img_fol = time.strftime("%Y-%m-%d")
        current_time_img = time.strftime("%Y-%m-%d_%H:%M:%S")

        direction_folder = "vehicle_img_in" if direction == "IN" else "vehicle_img_out"
        stream_folder_path = os.path.join(config.SAVED_FRAME_DIR, current_time_img_fol, direction_folder, f"stream_{stream_index}")

        os.makedirs(stream_folder_path, exist_ok=True)
        
        # Modify filename to indicate it's a cropped image
        img_path = os.path.join(stream_folder_path, f"{current_time_img}_{vehicle_label}_{object_id}.jpg")

        # First, get the full frame buffer
        n_frame = pyds.get_nvds_buf_surface(hash(gst_buffer), frame_meta.batch_id)
        if n_frame is None:
            print(f"Error: Could not get GstBuffer surface for stream {stream_index}")
            return

        # Convert the full frame to a NumPy array
        full_frame = np.array(n_frame, copy=True, order='C')
        full_frame = cv2.cvtColor(full_frame, cv2.COLOR_RGBA2BGRA)

        # Get the bounding box coordinates
        rect_params = obj_meta.rect_params
        top = int(rect_params.top)
        left = int(rect_params.left)
        width = int(rect_params.width)
        height = int(rect_params.height)
        
        # Get the dimensions of the full frame
        frame_height, frame_width, _ = full_frame.shape

        # Sanitize coordinates to ensure they are within frame boundaries
        crop_top = max(0, top)
        crop_left = max(0, left)
        crop_bottom = min(frame_height, top + height)
        crop_right = min(frame_width, left + width)

        # If the sanitized bbox is invalid (e.g., width or height is zero), skip saving
        if crop_right <= crop_left or crop_bottom <= crop_top:
            print(f"Skipping save for invalid bbox on frame {frame_number} (ID: {object_id})")
            if is_aarch64(): # Unmap the buffer even if we don't save
                pyds.unmap_nvds_buf_surface(hash(gst_buffer), frame_meta.batch_id)
            return

        # Crop the bounding box region from the full frame using NumPy slicing
        cropped_image = full_frame[crop_top:crop_bottom, crop_left:crop_right]

        # Save the cropped image
        cv2.imwrite(img_path, cropped_image)
        
        # On Jetson, unmap the buffer after all operations are complete
        if is_aarch64():
            pyds.unmap_nvds_buf_surface(hash(gst_buffer), frame_meta.batch_id)

        return img_path.replace("\\", "/")
            
    except Exception as e:
        print(f"Error in save_crossing_frame: {e}")
# --- END of modification ---

def is_inside_polygon(point, polygon):
    x, y = point; n = len(polygon); inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y: xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters: inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def initialize_csv_logging():
    """Initializes CSV log files and creates the directory for saved frames."""
    os.makedirs(os.path.dirname(config.IN_CSV_LOG_FILE), exist_ok=True)
    os.makedirs(os.path.dirname(config.OUT_CSV_LOG_FILE), exist_ok=True)
    if not os.path.isfile(config.IN_CSV_LOG_FILE):
        with open(config.IN_CSV_LOG_FILE, mode='w', newline='') as file: writer = csv.writer(file); writer.writerow(["Timestamp", "Class", "Object ID", "Source Index", "img_path"])
    if not os.path.isfile(config.OUT_CSV_LOG_FILE):
        with open(config.OUT_CSV_LOG_FILE, mode='w', newline='') as file: writer = csv.writer(file); writer.writerow(["Timestamp", "Class", "Object ID", "Source Index", "img_path"])
    
    os.makedirs(config.SAVED_FRAME_DIR, exist_ok=True)


def log_to_csv(event_type, object_id, class_id, stream_index, img_path=None):
    current_time = time.strftime("%Y-%m-%d %H:%M:%S")
    class_name = config.vehicle_labels.get(class_id, "Unknown")
    file_path = config.IN_CSV_LOG_FILE if event_type == "IN" else config.OUT_CSV_LOG_FILE

    with open(file_path, mode='a', newline='') as file:
        writer = csv.writer(file)
        row = [current_time, class_name, object_id, stream_index + 1]
        if img_path:
            row.append(img_path)
        writer.writerow(row)
        file.flush()

def intersect(A, B, C, D):
    def ccw(A, B, C): return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

def draw_roi(display_meta, roi_polygon_coords):
    roi_color = pyds.NvOSD_ColorParams(); roi_color.red = 0.0; roi_color.green = 1.0; roi_color.blue = 0.0; roi_color.alpha = 1.0
    for i in range(len(roi_polygon_coords) - 1):
        p1, p2 = roi_polygon_coords[i], roi_polygon_coords[i+1]
        line_params = display_meta.line_params[display_meta.num_lines]
        line_params.x1, line_params.y1, line_params.x2, line_params.y2 = p1[0], p1[1], p2[0], p2[1]
        line_params.line_width = 3
        line_params.line_color = roi_color
        display_meta.num_lines += 1

def draw_line(display_meta, line_coords, color, width=4):
    line_params = display_meta.line_params[display_meta.num_lines]
    line_params.x1, line_params.y1 = line_coords[0]; line_params.x2, line_params.y2 = line_coords[1]
    line_params.line_width = width
    line_params.line_color.red, line_params.line_color.green, line_params.line_color.blue, line_params.line_color.alpha = color
    display_meta.num_lines += 1

def nvanalytics_src_pad_buffer_probe(pad, info, u_data):
    global last_json_update_time
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list

    while l_frame:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break

        stream_index = frame_meta.pad_index
        current_time = time.time()

        if stream_index not in vehicle_in_counts:
            for class_id in config.vehicle_labels.keys():
                vehicle_in_counts.setdefault(stream_index, {})[class_id] = 0
                vehicle_out_counts.setdefault(stream_index, {})[class_id] = 0

        line_conf = config.LINE_CONFIGS.get(stream_index, {'in_line': [(0,0), (0,0)], 'out_line': [(0,0), (0,0)]})
        in_line, out_line = line_conf['in_line'], line_conf['out_line']

        l_obj = frame_meta.obj_meta_list
        while l_obj:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break

            rect_params = obj_meta.detector_bbox_info.org_bbox_coords
            center = (int(rect_params.left + rect_params.width / 2), int(rect_params.top + rect_params.height / 2))

            if is_inside_polygon(center, config.ROI_POLYGON):
                class_id = obj_meta.class_id
                object_id = obj_meta.object_id

                if class_id in config.vehicle_labels and object_id != 0xFFFFFFFF:
                    history = track_history[stream_index][object_id]
                    history.append(center)
                    if len(history) > 30:
                        history.pop(0)

                    if len(history) >= 2 and object_id not in crossed_ids[stream_index]:
                        if intersect(in_line[0], in_line[1], history[-2], history[-1]):
                            vehicle_in_counts[stream_index][class_id] += 1
                            crossed_ids[stream_index].add(object_id)
                            if config.FRAME_SAVE_TRIGGER.upper() in ["IN", "BOTH"]:
                                img_path = save_crossing_frame(gst_buffer, frame_meta, obj_meta, "IN")
                                log_to_csv("IN", object_id, class_id, stream_index, img_path=img_path)
                            else:
                                log_to_csv("IN", object_id, class_id, stream_index)

                        elif intersect(out_line[0], out_line[1], history[-2], history[-1]):
                            vehicle_out_counts[stream_index][class_id] += 1
                            crossed_ids[stream_index].add(object_id)
                            if config.FRAME_SAVE_TRIGGER.upper() in ["OUT", "BOTH"]:
                                img_path = save_crossing_frame(gst_buffer, frame_meta, obj_meta, "OUT")
                                log_to_csv("OUT", object_id, class_id, stream_index, img_path=img_path)
                            else:
                                log_to_csv("OUT", object_id, class_id, stream_index)

            try:
                l_obj = l_obj.next
            except StopIteration:
                break

        display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        person_class_id = list(config.vehicle_labels.keys())[0]
        in_count = vehicle_in_counts.get(stream_index, {}).get(person_class_id, 0)
        out_count = vehicle_out_counts.get(stream_index, {}).get(person_class_id, 0)
        text = "IN        |        OUT\n"
        for class_id, label in vehicle_labels.items():
            text += f"{label}: {vehicle_in_counts[stream_index].get(class_id, 0):<10} {label}: {vehicle_out_counts[stream_index].get(class_id, 0)}\n"
        display_meta.num_labels = 1
        py_nvosd_text_params = display_meta.text_params[0]
        py_nvosd_text_params.display_text = text
        py_nvosd_text_params.x_offset = 30
        py_nvosd_text_params.y_offset = 40
        py_nvosd_text_params.font_params.font_name = "Serif"
        py_nvosd_text_params.font_params.font_size = 18
        py_nvosd_text_params.font_params.font_color.red = 1.0
        py_nvosd_text_params.font_params.font_color.green = 1.0
        py_nvosd_text_params.font_params.font_color.blue = 1.0
        py_nvosd_text_params.font_params.font_color.alpha = 1.0
        py_nvosd_text_params.set_bg_clr = 1
        py_nvosd_text_params.text_bg_clr.red = 0.0
        py_nvosd_text_params.text_bg_clr.green = 0.0
        py_nvosd_text_params.text_bg_clr.blue = 0.0
        py_nvosd_text_params.text_bg_clr.alpha = 0.8
        draw_line(display_meta, in_line, color=(0.0, 0.0, 1.0, 1.0))
        draw_line(display_meta, out_line, color=(1.0, 0.0, 0.0, 1.0))
        draw_roi(display_meta, config.ROI_POLYGON)
        pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)

        try:
            l_frame = l_frame.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK