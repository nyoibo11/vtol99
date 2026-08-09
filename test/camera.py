"""
test/camera.py — Standalone Camera Diagnostic Tool
====================================================
Gunakan script ini untuk memverifikasi kamera sebelum menjalankan sistem penuh.

Fitur:
  - Deteksi otomatis semua kamera yang tersedia (/dev/video*)
  - Tes buka kamera dengan backend V4L2 dan GStreamer
  - Ukur FPS aktual dari kamera
  - Simpan test frame sebagai JPEG (karena headless = tidak ada imshow)
  - Tampilkan info: resolusi, FPS, channel, brightness

Cara pakai (dari folder backend/):
  python3 test/camera.py                     # Tes kamera index 0
  python3 test/camera.py --index 1           # Tes kamera index 1
  python3 test/camera.py --scan              # Scan semua kamera yang tersedia
  python3 test/camera.py --gstreamer         # Tes dengan GStreamer pipeline (Pi Camera)
  python3 test/camera.py --frames 100        # Tangkap 100 frame untuk ukur FPS
  python3 test/camera.py --save output.jpg   # Simpan frame ke file tertentu
"""

from __future__ import annotations

import argparse
import sys
import os
import time
import glob

import cv2
import numpy as np


# ── ANSI Color helpers ─────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def ok(msg: str):   print(f"  {GREEN}✓{RESET} {msg}")
def warn(msg: str): print(f"  {YELLOW}⚠{RESET} {msg}")
def err(msg: str):  print(f"  {RED}✗{RESET} {msg}")
def info(msg: str): print(f"  {CYAN}→{RESET} {msg}")
def header(msg: str): print(f"\n{BOLD}{CYAN}{msg}{RESET}")


# ── Camera Scanner ─────────────────────────────────────────────────────────────
def scan_cameras(max_index: int = 10) -> list[int]:
    """
    Scan untuk kamera yang tersedia menggunakan dua metode:
    1. Cek /dev/video* (Linux/Raspberry Pi)
    2. Coba buka cv2.VideoCapture per index
    """
    header("Scanning available cameras...")
    found: list[int] = []

    # Metode 1: /dev/video* (lebih cepat di Linux)
    dev_videos = sorted(glob.glob("/dev/video*"))
    if dev_videos:
        info(f"Devices found: {', '.join(dev_videos)}")
    else:
        warn("No /dev/video* devices found (normal on non-Linux OS)")

    # Metode 2: Coba buka via OpenCV
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                ok(f"Camera index {i} — AVAILABLE")
                found.append(i)
            else:
                warn(f"Camera index {i} — opens but cannot grab frame")
            cap.release()
        else:
            pass  # Skip missing cameras silently

    if not found:
        err("No working cameras found!")
    else:
        ok(f"Total working cameras: {len(found)} → indices: {found}")
    return found


# ── GStreamer Pipeline Test ────────────────────────────────────────────────────
def test_gstreamer(output_file: str = "test/frame_gstreamer.jpg") -> bool:
    """
    Tes GStreamer pipeline untuk Raspberry Pi Camera (libcamera atau v4l2src).
    """
    header("Testing GStreamer Pipeline (Pi Camera / libcamera)")

    pipelines = [
        # Pi Camera V3 (libcamera2 + appsink)
        "libcamerasrc ! video/x-raw,width=640,height=480,framerate=30/1 ! videoconvert ! appsink",
        # Pi Camera V2 (v4l2 dengan hardware encode)
        "v4l2src device=/dev/video0 ! video/x-raw,width=640,height=480 ! videoconvert ! appsink",
        # Generic fallback
        "v4l2src ! videoconvert ! appsink",
    ]

    for pipeline in pipelines:
        info(f"Trying: {pipeline[:60]}...")
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                ok(f"GStreamer pipeline works! Frame shape: {frame.shape}")
                save_frame(frame, output_file)
                cap.release()
                return True
            else:
                warn("Pipeline opens but cannot grab frame")
        else:
            warn("Pipeline failed to open")
        cap.release()

    err("All GStreamer pipelines failed. Check gstreamer1.0-* packages.")
    return False


# ── Frame Saver ───────────────────────────────────────────────────────────────
def save_frame(frame: np.ndarray, path: str):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    success = cv2.imwrite(path, frame)
    if success:
        size_kb = os.path.getsize(path) / 1024
        ok(f"Frame saved → {path} ({size_kb:.1f} KB)")
    else:
        err(f"Failed to save frame to {path}")


# ── Frame Info ────────────────────────────────────────────────────────────────
def print_frame_info(frame: np.ndarray):
    h, w, c = frame.shape
    mean_b, mean_g, mean_r = cv2.mean(frame)[:3]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()  # sharpness metric

    info(f"Resolution  : {w} x {h} px, {c} channels")
    info(f"Mean color  : R={mean_r:.0f}  G={mean_g:.0f}  B={mean_b:.0f}")
    info(f"Sharpness   : {laplacian_var:.1f} (Laplacian variance, higher = sharper)")
    if laplacian_var < 10:
        warn("Frame looks blurry or dark — check lens cap / lighting")
    else:
        ok("Frame sharpness looks good")


# ── FPS Benchmark ─────────────────────────────────────────────────────────────
def benchmark_fps(cap: cv2.VideoCapture, n_frames: int = 60) -> float:
    header(f"Benchmarking actual FPS over {n_frames} frames...")
    times: list[float] = []
    for i in range(n_frames):
        t0 = time.perf_counter()
        ret, _ = cap.read()
        t1 = time.perf_counter()
        if not ret:
            err(f"Frame grab failed at frame {i}")
            break
        times.append(t1 - t0)
        if (i + 1) % 20 == 0:
            info(f"  Captured {i + 1}/{n_frames} frames...")

    if len(times) < 2:
        err("Not enough frames captured for FPS measurement")
        return 0.0

    total_time = sum(times)
    actual_fps = len(times) / total_time
    avg_ms = (total_time / len(times)) * 1000
    min_ms = min(times) * 1000
    max_ms = max(times) * 1000

    ok(f"Actual FPS   : {actual_fps:.1f} fps")
    info(f"Avg latency  : {avg_ms:.1f} ms/frame")
    info(f"Min latency  : {min_ms:.1f} ms  |  Max: {max_ms:.1f} ms")

    if actual_fps < 15:
        warn("FPS is low. Consider lowering resolution or using hardware encode.")
    elif actual_fps >= 25:
        ok("FPS is good for real-time streaming")

    return actual_fps


# ── Main Camera Test ──────────────────────────────────────────────────────────
def test_camera(
    index: int,
    n_frames: int,
    output_file: str,
    backend: int = cv2.CAP_V4L2,
) -> bool:
    backend_name = "V4L2" if backend == cv2.CAP_V4L2 else "AUTO"
    header(f"Testing Camera Index {index} ({backend_name})")

    # ── Open ──────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        # Fallback ke CAP_ANY
        info("V4L2 failed, retrying with auto-backend...")
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            err(f"Cannot open camera index {index}")
            return False

    ok(f"Camera {index} opened successfully")

    # ── Camera Properties ─────────────────────────────────────────────────────
    info("Setting resolution 640x480 @ 30fps...")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    actual_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nominal_fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc_int  = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str  = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])
    backend_id  = int(cap.get(cv2.CAP_PROP_BACKEND))

    info(f"Actual resolution: {actual_w} x {actual_h}")
    info(f"Nominal FPS      : {nominal_fps:.0f}")
    info(f"FOURCC codec     : {fourcc_str} ({fourcc_int})")
    info(f"Backend ID       : {backend_id}")

    # ── Grab first frame ──────────────────────────────────────────────────────
    header("Grabbing test frame...")
    ret, frame = cap.read()
    if not ret or frame is None:
        err("Cannot read frame from camera!")
        cap.release()
        return False
    ok("Frame grabbed successfully")

    print_frame_info(frame)
    save_frame(frame, output_file)

    # ── FPS Benchmark ─────────────────────────────────────────────────────────
    if n_frames > 1:
        benchmark_fps(cap, n_frames)

    cap.release()
    ok("Camera released")
    return True


# ── CLI Entry Point ───────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="VTOL Camera Diagnostic Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--index", type=int, default=0,
                        help="Camera index to test (default: 0)")
    parser.add_argument("--scan", action="store_true",
                        help="Scan and list all available cameras")
    parser.add_argument("--gstreamer", action="store_true",
                        help="Test GStreamer pipeline (for Pi Camera via libcamera)")
    parser.add_argument("--frames", type=int, default=60,
                        help="Number of frames for FPS benchmark (default: 60)")
    parser.add_argument("--save", type=str, default="test/frame_test.jpg",
                        help="Output path for test frame JPEG (default: test/frame_test.jpg)")
    args = parser.parse_args()

    print(f"\n{BOLD}{'='*52}{RESET}")
    print(f"{BOLD}  VTOL Camera Diagnostic Tool{RESET}")
    print(f"{BOLD}  OpenCV version: {cv2.__version__}{RESET}")
    print(f"{BOLD}{'='*52}{RESET}")

    success = True

    if args.scan:
        available = scan_cameras()
        if not available:
            sys.exit(1)

    elif args.gstreamer:
        success = test_gstreamer(output_file=args.save)

    else:
        success = test_camera(
            index=args.index,
            n_frames=args.frames,
            output_file=args.save,
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{BOLD}{'='*52}{RESET}")
    if success:
        print(f"{BOLD}{GREEN}  ✓ Camera test PASSED{RESET}")
        print(f"  Frame saved: {args.save}")
    else:
        print(f"{BOLD}{RED}  ✗ Camera test FAILED{RESET}")
        print(f"  Tips:")
        print(f"    - Run: python3 test/camera.py --scan   (temukan index kamera)")
        print(f"    - Pastikan kamera terhubung ke Raspberry Pi")
        print(f"    - Cek: ls /dev/video*")
        print(f"    - Untuk Pi Camera: python3 test/camera.py --gstreamer")
    print(f"{BOLD}{'='*52}{RESET}\n")

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
