import cv2
import numpy as np
import psutil
import time
import os
import pandas as pd
from openpyxl import load_workbook, Workbook
from concurrent.futures import ThreadPoolExecutor
import matplotlib.pyplot as plt
import threading
from functools import wraps
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

import json

# ── Profiling Infrastructure (same as rparallel_he3_profiled.py) ──

LOG_DIR = Path("comparison_report/profile_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

_timing_stack = threading.local()

def _current_stack():
    if not hasattr(_timing_stack, 'frames'):
        _timing_stack.frames = []
    return _timing_stack.frames

timing_stats = defaultdict(lambda: {
    'total_time': 0.0, 'call_count': 0,
    'min_time': float('inf'), 'max_time': 0.0
})

def time_function(func):
    """Decorator to measure exclusive wall-clock time of functions."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        stack = _current_stack()
        frame = {'start': time.perf_counter(), 'child_time': 0.0}
        stack.append(frame)
        try:
            return func(*args, **kwargs)
        finally:
            end = time.perf_counter()
            f = stack.pop()
            elapsed = end - f['start']
            exclusive = max(0.0, elapsed - f['child_time'])
            s = timing_stats[func.__name__]
            s['total_time'] += exclusive
            s['call_count'] += 1
            s['min_time'] = min(s['min_time'], elapsed)
            s['max_time'] = max(s['max_time'], elapsed)
            if stack:
                stack[-1]['child_time'] += elapsed
    return wrapper

def print_profiling_results(exec_time, stats):
    print(f"\n{'=' * 90}")
    print("FUNCTION EXCLUSIVE WALL-CLOCK TIME ANALYSIS")
    print(f"{'=' * 90}")
    header = f"{'Function':<40} {'Calls':>8} {'Excl(s)':>10} {'Avg(ms)':>10} {'Min(ms)':>10} {'Max(ms)':>10}"
    print(header)
    print('-' * 90)

    if not stats:
        print("  (no profiling data)")
    else:
        total_profiled = 0.0
        sorted_stats = sorted(stats.items(), key=lambda x: -x[1]['total_time'])
        for name, s in sorted_stats:
            t = s['total_time']
            c = s['call_count']
            total_profiled += t
            avg_ms = (t / c * 1000) if c else 0
            mn = s.get('min_time')
            mx = s.get('max_time', 0)
            mn_ms = (mn * 1000) if mn is not None else 0
            mx_ms = mx * 1000
            pct = (t / exec_time * 100) if exec_time > 0 else 0
            print(f"{name:<40} {c:>8} {t:>10.4f} {avg_ms:>10.4f} {mn_ms:>10.4f} {mx_ms:>10.4f}  ({pct:>5.1f}%)")

        print(f"\nProfiled Functions: {total_profiled:.2f}s")
        print(f"Total Execution:   {exec_time:.2f}s")
        overhead = ((exec_time - total_profiled) / exec_time * 100) if exec_time > 0 else 0
        print(f"Overhead (IO/sync): {overhead:.1f}%")
    print(f"{'=' * 90}")

# Load configuration from JSON file
with open("user_input_data.json", "r") as file:
    config = json.load(file)

# Extract parameters
video_path = config["video"]
color_channel = config["color_channel"]
rows, cols = config["grids"]["rows"], config["grids"]["cols"]

roi1_x, roi1_y, roi1_width, roi1_height = 238, 161, 568, 140
num_rows, num_cols = rows, cols

grid_width1 = roi1_width // num_cols
grid_height1 = roi1_height // num_rows
# grid_width2 = roi2_width // num_cols
# grid_height2 = roi2_height // num_rows

frame_count = 0
start_time = time.time()

result_matrix1 = np.zeros((num_rows, num_cols), dtype=int)
result_matrix2 = np.zeros((num_rows, num_cols), dtype=int)

# Support either a video file or a directory of images (DETRAC sequences)
def load_image_sequence(path):
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    files = [f for f in os.listdir(path) if f.lower().endswith(exts)]
    files.sort()
    return [os.path.join(path, f) for f in files]

is_image_sequence = os.path.isdir(video_path)
image_files = []
cap = None
if is_image_sequence:
    image_files = load_image_sequence(video_path)
    if len(image_files) < 2:
        raise ValueError(f"Image sequence at {video_path} must contain at least 2 images")
    first_img = cv2.imread(image_files[0])
    h, w = first_img.shape[:2]
    total_frames = len(image_files) - 1

else:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1


fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('seq_output.mp4', fourcc, 20.0, (w, h))

if not os.path.exists('output_seq'):
    os.makedirs('output_seq')

# Create a generator to yield successive frame pairs regardless of source
def frame_pair_generator():
    if is_image_sequence:
        for i in range(len(image_files) - 1):
            f1 = cv2.imread(image_files[i])
            f2 = cv2.imread(image_files[i + 1])
            if f1 is None or f2 is None:
                continue
            yield f1, f2
    else:
        ret, f1 = cap.read()
        if not ret:
            return
        ret, f2 = cap.read()
        while ret and f1 is not None and f2 is not None:
            yield f1, f2
            f1 = f2
            ret, f2 = cap.read()

excel_file_path = 'result_matrix1.xlsx'

def append_to_excel(result_matrix):
    try:
        workbook = load_workbook(excel_file_path)
        sheet = workbook.active
    except Exception as e:
        print(f"Error loading workbook: {e}. Creating a new one.")
        workbook = Workbook()
        sheet = workbook.active

    result_df = pd.DataFrame(result_matrix)

    next_row = sheet.max_row + 2 if sheet.max_row > 1 else 1 

    for row_index, row in enumerate(result_df.values):
        for col_index, value in enumerate(row):
            sheet.cell(row=next_row + row_index, column=col_index + 1, value=value)

    workbook.save(excel_file_path)

@time_function
def process_channel(channel):
    blur = cv2.GaussianBlur(channel, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=3)
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return contours

@time_function
def apply_histogram_equalization(frame, roi_x, roi_y, roi_width, roi_height, channel_choice):
    roi = frame[roi_y:roi_y + roi_height, roi_x:roi_x + roi_width]
    if channel_choice == 'gray':
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_equalized = cv2.equalizeHist(roi_gray)
        frame[roi_y:roi_y + roi_height, roi_x:roi_x + roi_width] = cv2.cvtColor(roi_equalized, cv2.COLOR_GRAY2BGR)
    else:

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        if channel_choice == 'H':
            h = cv2.equalizeHist(h)

        elif channel_choice == 'S':
            s = cv2.equalizeHist(s)
        elif channel_choice == 'V':
            v = cv2.equalizeHist(v)
        hsv_equalized = cv2.merge([h, s, v])
        frame[roi_y:roi_y + roi_height, roi_x:roi_x + roi_width] = cv2.cvtColor(hsv_equalized, cv2.COLOR_HSV2BGR)
    return frame

@time_function
def process_hsv(frame1, frame2, channels, channel_choice):
    frame1 = apply_histogram_equalization(frame1, roi1_x, roi1_y, roi1_width, roi1_height, channel_choice)
    frame2 = apply_histogram_equalization(frame2, roi1_x, roi1_y, roi1_width, roi1_height, channel_choice)
    # frame1 = apply_histogram_equalization(frame1, roi2_x, roi2_y, roi2_width, roi2_height, channel_choice)
    # frame2 = apply_histogram_equalization(frame2, roi2_x, roi2_y, roi2_width, roi2_height, channel_choice)
    
    diff = cv2.absdiff(frame1, frame2)
    hsv = cv2.cvtColor(diff, cv2.COLOR_BGR2HSV)
    channels_data = [cv2.split(hsv)[i] for i in channels]
    return channels_data


@time_function
def process_grayscale(frame1, frame2, channel_choice):
    frame1 = apply_histogram_equalization(frame1, roi1_x, roi1_y, roi1_width, roi1_height, channel_choice)
    frame2 = apply_histogram_equalization(frame2, roi1_x, roi1_y, roi1_width, roi1_height, channel_choice)
    # frame1 = apply_histogram_equalization(frame1, roi2_x, roi2_y, roi2_width, roi2_height, channel_choice)
    # frame2 = apply_histogram_equalization(frame2, roi2_x, roi2_y, roi2_width, roi2_height, channel_choice)
    
    diff = cv2.absdiff(frame1, frame2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    return [gray]

@time_function
def process_grid_cell(args):
    roi_x, roi_y, grid_width, grid_height, frame, channels_data = args
    result = 0
    detection_flags = []
    for channel in channels_data:
        grid_channel = channel[roi_y:roi_y + grid_height, roi_x:roi_x + grid_width]
        contours = process_channel(grid_channel)
        detection_flags.append(any(cv2.contourArea(contour) >= 100 for contour in contours))
    if all(detection_flags):
        result = 1
    return result

@time_function
def process_grid(roi_x, roi_y, grid_width, grid_height, result_matrix, channels_data, frame):
    for row in range(num_rows):
        for col in range(num_cols):
            grid_x = roi_x + col * grid_width
            grid_y = roi_y + row * grid_height
            grid_frame = frame[grid_y:grid_y + grid_height, grid_x:grid_x + grid_width]

            if grid_frame.size == 0:
                continue

            detection_flags = []
            for channel in channels_data:
                grid_channel = channel[grid_y:grid_y + grid_height, grid_x:grid_x + grid_width]
                contours = process_channel(grid_channel)
                detection_flags.append(any(cv2.contourArea(contour) >= 100 for contour in contours))
            # AND
            if all(detection_flags):
                result_matrix[row, col] = 1


user_choice = color_channel  # This can be 'H', 'S', 'V', or 'gray'
he_choice = 'V'  # User's choice for histogram equalization

choices = {
    'H': [0],
    'S': [1],
    'V': [2],
    'H+S': [0, 1],
    'H+V': [0, 2],
    'S+V': [1, 2],
    'H+S+V': [0, 1, 2],
    'gray': 'gray'
}

channels = choices[user_choice]
frame_times = []
memory_usages = []

def main():
    global frame_count
    for f1, f2 in tqdm(frame_pair_generator(), total=total_frames, desc="Processing"):
        frame_count += 1

        if f1.shape[:2] != f2.shape[:2]:
            continue

        frame_start_time = time.time()

        if channels == 'gray':
            channels_data = process_grayscale(f1, f2, he_choice)
        else:
            channels_data = process_hsv(f1, f2, channels, he_choice)

        result_matrix1.fill(0)

        process_grid(roi1_x, roi1_y, grid_width1, grid_height1, result_matrix1, channels_data, f1)

        for row in range(num_rows):
            for col in range(num_cols):
                if result_matrix1[row, col] == 0:
                    grid_x = roi1_x + col * grid_width1
                    grid_y = roi1_y + row * grid_height1
                    cv2.rectangle(f1, (grid_x, grid_y), (grid_x + grid_width1, grid_y + grid_height1), (0, 0, 255), 2)

        for row in range(num_rows):
            for col in range(num_cols):
                if result_matrix1[row, col] == 1:
                    grid_x = roi1_x + col * grid_width1
                    grid_y = roi1_y + row * grid_height1
                    cv2.rectangle(f1, (grid_x, grid_y), (grid_x + grid_width1, grid_y + grid_height1), (0, 255, 0), 2)

        frame_end_time = time.time()
        frame_time = frame_end_time - frame_start_time
        frame_times.append(frame_time)

        memory_usage = psutil.Process().memory_info().rss / (1024 * 1024)
        memory_usages.append(memory_usage)

        cv2.putText(f1, "Frame: {}".format(frame_count), (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        out.write(f1)

        output_filename = f'output_seq/frame_{frame_count:04d}.jpg'
        cv2.imwrite(output_filename, f1)

        # if cv2.waitKey(1) == 27:  # Reduce delay
        #     break

    end_time = time.time()
    execution_time = end_time - start_time
    print("Execution Time: {:.2f} seconds".format(execution_time))

    total_memory_usage = psutil.Process().memory_info().rss
    print("Total Memory Usage: {:.2f} MB".format(total_memory_usage / (1024 * 1024)))

    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass
    out.release()
    cv2.destroyAllWindows()
    print("frames: "f"{frame_count}")

if __name__ == '__main__':
    main()

    end_time = time.time()
    execution_time = end_time - start_time
    print_profiling_results(execution_time, timing_stats)
