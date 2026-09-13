import cv2
import os
import json
import time
import argparse
import threading
import socket
import struct
from pathlib import Path

# ── Default source (hardcoded to avoid circular config) ─────────
DEFAULT_SOURCE = r"D:\Honors\IIT-Hyd-Intern\DETRAC-Images\DETRAC-Images\MVI_39761"


class FrameBuffer:
    """Thread-safe single-frame JPEG buffer."""
    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg = None
        self._event = threading.Event()

    def update(self, frame):
        _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        with self._lock:
            self._jpeg = jpeg.tobytes()
        self._event.set()

    def get_jpeg(self):
        self._event.wait(timeout=2.0)
        with self._lock:
            return self._jpeg


frame_buffer = FrameBuffer()
camera_running = True


def load_image_sequence(path):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    files = sorted(f for f in os.listdir(path)
                   if Path(f).suffix.lower() in exts)
    return [os.path.join(path, f) for f in files]


def camera_thread(source, fps, loop):
    """Reads frames and pushes to buffer at the specified FPS."""
    global camera_running
    delay = 1.0 / fps
    is_seq = os.path.isdir(source)
    total_frames = 0
    start = time.time()

    while camera_running:
        if is_seq:
            files = load_image_sequence(source)
            if not files:
                print("  [Camera] ERROR: No images found")
                camera_running = False
                return

            for fpath in files:
                if not camera_running:
                    return
                frame = cv2.imread(fpath)
                if frame is None:
                    continue
                frame_buffer.update(frame)
                total_frames += 1
                if total_frames % 200 == 0:
                    elapsed = time.time() - start
                    print(f"  [Camera] Frame {total_frames:>5d} | "
                          f"Actual: {total_frames/elapsed:.1f} FPS | "
                          f"Target: {fps:.0f} FPS")
                time.sleep(delay)
        else:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print("  [Camera] ERROR: Cannot open", source)
                camera_running = False
                return
            while camera_running:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_buffer.update(frame)
                total_frames += 1
                if total_frames % 200 == 0:
                    elapsed = time.time() - start
                    print(f"  [Camera] Frame {total_frames:>5d} | "
                          f"Actual: {total_frames/elapsed:.1f} FPS")
                time.sleep(delay)
            cap.release()

        if not loop:
            print(f"\n  [Camera] Sequence done ({total_frames} frames)")
            print("  [Camera] Holding last frame (Ctrl+C to stop)")
            while camera_running:
                time.sleep(1)
            return

        print(f"  [Camera] Looping sequence...")


def handle_mjpeg_client(conn, addr):
    """Send MJPEG multipart stream to a single HTTP client."""
    global camera_running
    try:
        # Read & discard the HTTP request
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(4096)
            if not chunk:
                return
            data += chunk

        # Send HTTP response with MJPEG multipart headers
        header = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
            "Cache-Control: no-cache, no-store\r\n"
            "Pragma: no-cache\r\n"
            "Connection: close\r\n"
            "\r\n"
        )
        conn.sendall(header.encode())

        frame_count = 0
        while camera_running:
            jpeg = frame_buffer.get_jpeg()
            if jpeg is None:
                time.sleep(0.02)
                continue

            # MJPEG boundary + JPEG data
            part = (
                f"--frame\r\n"
                f"Content-Type: image/jpeg\r\n"
                f"Content-Length: {len(jpeg)}\r\n"
                f"\r\n"
            ).encode() + jpeg + b"\r\n"
            conn.sendall(part)

            frame_count += 1
            time.sleep(0.035)  # ~28 FPS output rate

    except (BrokenPipeError, ConnectionResetError,
            ConnectionAbortedError, OSError):
        pass
    finally:
        conn.close()
        print(f"  [Stream] Client {addr[0]}:{addr[1]} disconnected "
              f"({frame_count} frames sent)")


def serve_mjpeg(port):
    """Raw TCP server that accepts HTTP connections and serves MJPEG."""
    global camera_running
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.settimeout(1.0)
    server.bind(('0.0.0.0', port))
    server.listen(5)
    print(f"  [Server] Listening on port {port}...")

    while camera_running:
        try:
            conn, addr = server.accept()
            print(f"  [Stream] Client connected: {addr[0]}:{addr[1]}")
            t = threading.Thread(target=handle_mjpeg_client,
                                 args=(conn, addr), daemon=True)
            t.start()
        except socket.timeout:
            continue
        except OSError:
            break

    server.close()


def main():
    global camera_running

    parser = argparse.ArgumentParser(
        description="Simulate a CCTV camera via MJPEG HTTP stream")
    parser.add_argument("--source", type=str, default=None,
                        help="Image-sequence dir or video file "
                             f"(default: {DEFAULT_SOURCE})")
    parser.add_argument("--fps", type=float, default=64,
                        help="Stream FPS (default: 64)")
    parser.add_argument("--port", type=int, default=8090,
                        help="HTTP port (default: 8090)")
    parser.add_argument("--loop", action="store_true",
                        help="Loop the sequence forever")
    args = parser.parse_args()

    # ── Determine source (never read from user_input_data.json to
    #    avoid circular reference) ──
    source = args.source if args.source else DEFAULT_SOURCE

    is_seq = os.path.isdir(source)
    n_frames = len(load_image_sequence(source)) if is_seq else "video"
    duration = f"{int(n_frames)/args.fps:.1f}s" if is_seq else "N/A"

    print("=" * 60)
    print("  CCTV CAMERA SIMULATOR")
    print("=" * 60)
    print(f"  Source    : {source}")
    print(f"  Type      : {'Image sequence' if is_seq else 'Video file'}")
    print(f"  Frames    : {n_frames}")
    print(f"  Stream FPS: {args.fps}")
    if is_seq:
        print(f"  Duration  : {duration}")
    print(f"  Loop      : {'Yes' if args.loop else 'No'}")
    print(f"  Port      : {args.port}")
    print("-" * 60)
    print(f"  Stream URL: http://localhost:{args.port}/stream")
    print()
    print("  Connect with OpenCV:")
    print(f'    cap = cv2.VideoCapture("http://localhost:{args.port}/stream")')
    print()
    print("  Or set user_input_data.json video to:")
    print(f'    "http://localhost:{args.port}/stream"')
    print()
    print("  Press Ctrl+C to stop")
    print("=" * 60)

    # ── Start camera producer thread ──
    cam = threading.Thread(target=camera_thread,
                           args=(source, args.fps, args.loop),
                           daemon=True)
    cam.start()

    # Wait for first frame
    time.sleep(0.3)

    # ── Start MJPEG server (blocking) ──
    try:
        serve_mjpeg(args.port)
    except KeyboardInterrupt:
        print("\n\n  [Server] Shutting down...")
        camera_running = False
        time.sleep(0.5)
        print("  [Server] Done.")


if __name__ == '__main__':
    main()
