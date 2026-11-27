import cv2
import numpy as np
import psutil
import time
import os
import json
import threading
from functools import wraps
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from pathlib import Path


_timing_stack = threading.local()

def _current_stack():
    if not hasattr(_timing_stack, 'frames'):
        _timing_stack.frames = []
    return _timing_stack.frames


timing_stats = defaultdict(lambda: {
    'total_time': 0.0,
    'call_count': 0,
    'min_time': float('inf'),
    'max_time': 0.0
})


def time_function(func):
    """Exclusive wall-clock profiler"""

    @wraps(func)
    def wrapper(*args, **kwargs):

        stack = _current_stack()

        frame = {
            'start': time.perf_counter(),
            'child_time': 0.0
        }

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

with open("user_input_data.json", "r") as file:
    config = json.load(file)

video_path = config["video"]
color_channel = config["color_channel"]
rows, cols = config["grids"]["rows"], config["grids"]["cols"]

roi1_x, roi1_y, roi1_width, roi1_height = 680, 350, 200, 180
roi2_x, roi2_y, roi2_width, roi2_height = 360, 350, 200, 180

num_rows, num_cols = rows, cols

grid_width1 = roi1_width // num_cols
grid_height1 = roi1_height // num_rows

grid_width2 = roi2_width // num_cols
grid_height2 = roi2_height // num_rows


PIXEL_THRESHOLD = 100
TOTAL_CELLS = num_rows * num_cols

global_executor = ThreadPoolExecutor(max_workers=os.cpu_count())

CHANNEL_MAP = {
    'H': [0],
    'S': [1],
    'V': [2],
    'H+S': [0, 1],
    'H+V': [0, 2],
    'S+V': [1, 2],
    'H+S+V': [0, 1, 2],
    'gray': 'gray'
}

channels = CHANNEL_MAP[color_channel]


def load_image_sequence(path):

    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

    files = [
        f for f in os.listdir(path)
        if f.lower().endswith(exts)
    ]

    files.sort()

    return [os.path.join(path, f) for f in files]


is_image_sequence = os.path.isdir(video_path)

image_files = []
cap = None


if is_image_sequence:

    image_files = load_image_sequence(video_path)

    if len(image_files) < 2:
        raise ValueError("Need at least 2 images")

    first = cv2.imread(image_files[0])

    h, w = first.shape[:2]

    total_frames = len(image_files) - 1

else:

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Cannot open video")

    w = int(cap.get(3))
    h = int(cap.get(4))

    total_frames = int(cap.get(7)) - 1

def process_channel(channel):

    blur = cv2.GaussianBlur(channel, (5, 5), 0)

    _, thresh = cv2.threshold(
        blur, 20, 255, cv2.THRESH_BINARY
    )

    dilated = cv2.dilate(thresh, None, iterations=3)

    contours, _ = cv2.findContours(
        dilated,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return contours


def apply_histogram_equalization_single(
        frame, x, y, w, h):

    roi = frame[y:y + h, x:x + w]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    eq = cv2.equalizeHist(gray)

    frame[y:y + h, x:x + w] = cv2.cvtColor(
        eq, cv2.COLOR_GRAY2BGR
    )

    return frame


@time_function
def apply_histogram_equalization_parallel(frame):

    futures = [

        global_executor.submit(
            apply_histogram_equalization_single,
            frame, roi1_x, roi1_y,
            roi1_width, roi1_height
        ),

        global_executor.submit(
            apply_histogram_equalization_single,
            frame, roi2_x, roi2_y,
            roi2_width, roi2_height
        )
    ]

    for f in futures:
        frame = f.result()

    return frame


@time_function
def process_grayscale(f1, f2):

    f1 = apply_histogram_equalization_parallel(f1)
    f2 = apply_histogram_equalization_parallel(f2)

    diff = cv2.absdiff(f1, f2)

    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    return [gray]


@time_function
def process_hsv(f1, f2, chans):

    f1 = apply_histogram_equalization_parallel(f1)
    f2 = apply_histogram_equalization_parallel(f2)

    diff = cv2.absdiff(f1, f2)

    hsv = cv2.cvtColor(diff, cv2.COLOR_BGR2HSV)

    return [cv2.split(hsv)[i] for i in chans]


def process_grid_cell(args):

    x, y, w, h, channels_data = args

    flags = []

    for channel in channels_data:

        grid = channel[y:y + h, x:x + w]

        contours = process_channel(grid)

        flags.append(
            any(
                cv2.contourArea(c) >= PIXEL_THRESHOLD
                for c in contours
            )
        )

    return 1 if all(flags) else 0


@time_function
def process_grid(rx, ry, gw, gh, matrix, channels_data):

    args = [

        (
            rx + c * gw,
            ry + r * gh,
            gw, gh,
            channels_data
        )

        for r in range(num_rows)
        for c in range(num_cols)
    ]

    results = global_executor.map(
        process_grid_cell, args
    )

    for i, v in enumerate(results):

        r = i // num_cols
        c = i % num_cols

        matrix[r, c] = v


@time_function
def draw_grid(frame, rx, ry, gw, gh, matrix):

    for r in range(num_rows):
        for c in range(num_cols):

            x = rx + c * gw
            y = ry + r * gh

            color = (0, 255, 0) if matrix[r, c] else (0, 0, 255)

            cv2.rectangle(
                frame,
                (x, y),
                (x + gw, y + gh),
                color, 2
            )

def frame_pairs():

    if is_image_sequence:

        for i in range(len(image_files) - 1):

            f1 = cv2.imread(image_files[i])
            f2 = cv2.imread(image_files[i + 1])

            if f1 is not None and f2 is not None:
                yield f1, f2

    else:

        ret, f1 = cap.read()

        ret, f2 = cap.read()

        while ret:

            yield f1, f2

            f1 = f2
            ret, f2 = cap.read()


def main():

    start = time.time()

    out = cv2.VideoWriter(
        "output.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        20,
        (w, h)
    )

    mat1 = np.zeros((num_rows, num_cols), int)
    mat2 = np.zeros((num_rows, num_cols), int)

    density1 = []
    density2 = []

    frames = 0

    print("Threads:", os.cpu_count())
    print("Grid:", num_rows, "x", num_cols)
    print("Channel:", color_channel)

    pbar = tqdm(total=total_frames)

    for f1, f2 in frame_pairs():

        frames += 1

        if channels == 'gray':
            ch_data = process_grayscale(f1, f2)
        else:
            ch_data = process_hsv(f1, f2, channels)

        mat1.fill(0)
        mat2.fill(0)

        process_grid(
            roi1_x, roi1_y,
            grid_width1, grid_height1,
            mat1, ch_data
        )

        process_grid(
            roi2_x, roi2_y,
            grid_width2, grid_height2,
            mat2, ch_data
        )

        draw_grid(
            f1,
            roi1_x, roi1_y,
            grid_width1, grid_height1,
            mat1
        )

        draw_grid(
            f1,
            roi2_x, roi2_y,
            grid_width2, grid_height2,
            mat2
        )

        d1 = np.sum(mat1) / TOTAL_CELLS
        d2 = np.sum(mat2) / TOTAL_CELLS

        density1.append(d1)
        density2.append(d2)

        cv2.putText(
            f1, f"Frame: {frames}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 0, 255), 2
        )

        out.write(f1)

        pbar.update(1)

    pbar.close()

    out.release()

    global_executor.shutdown()

    elapsed = time.time() - start

    mem = psutil.Process().memory_info().rss / 1024**2

    print("\n========== RESULTS ==========")

    print("Time:", round(elapsed, 2), "s")
    print("Memory:", round(mem, 2), "MB")
    print("Frames:", frames)
    print("FPS:", round(frames / elapsed, 2))

    print("Lane1 Avg:", np.mean(density1))
    print("Lane2 Avg:", np.mean(density2))

    return elapsed

def print_profile(total):

    print("\n" + "=" * 90)
    print("FUNCTION PROFILING REPORT")
    print("=" * 90)

    print(f"{'Function':<30} {'Calls':>8} {'Time(s)':>10} {'Avg(ms)':>10}")

    print("-" * 90)

    for name, s in sorted(
            timing_stats.items(),
            key=lambda x: -x[1]['total_time']):

        t = s['total_time']
        c = s['call_count']

        avg = (t / c) * 1000 if c else 0

        print(f"{name:<30} {c:>8} {t:>10.3f} {avg:>10.3f}")

    print("=" * 90)

if __name__ == "__main__":

    print("\n===== PROFILED IMAGE/VIDEO PIPELINE =====\n")

    total = main()

    print_profile(total)

    print("\nDONE")
