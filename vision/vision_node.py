from __future__ import annotations
import cv2
import time
import logging
import multiprocessing
import numpy as np
from config.config import Config
from vision.object_detector import ObjectDetector

logger = logging.getLogger(__name__)


class VisionNode:
    """
    VisionNode captures frames from the camera (V4L2 / GStreamer) and:
      1. Runs object detection (placeholder → real model later)
      2. Puts vision data into vision_data_queue for AutonomyNode
      3. Puts raw frames into frame_queue for WebRTC streaming

    If the camera fails to open, it generates a synthetic test pattern
    so WebRTC still streams something (useful for UI testing without hardware).
    """

    RETRY_DELAY = 3.0  # seconds between camera open retries

    def __init__(
        self,
        frame_queue: multiprocessing.Queue,
        vision_data_queue: multiprocessing.Queue,
    ):
        self.frame_queue       = frame_queue
        self.vision_data_queue = vision_data_queue
        self.running           = False
        self.detector          = ObjectDetector()

    # ── Test pattern generator (when no camera) ────────────────────────────────
    def _make_test_frame(self) -> np.ndarray:
        """Generate an animated BGR frame for testing."""
        t = time.time()
        frame = np.zeros((Config.FRAME_HEIGHT, Config.FRAME_WIDTH, 3), dtype=np.uint8)
        # Scrolling scan-line effect
        y = int((t * 60) % Config.FRAME_HEIGHT)
        frame[max(0, y-2):y+2, :] = (0, 160, 255)
        # Grid
        for gx in range(0, Config.FRAME_WIDTH, 40):
            frame[:, gx] = (0, 40, 80)
        for gy in range(0, Config.FRAME_HEIGHT, 40):
            frame[gy, :] = (0, 40, 80)
        # Label
        cv2.putText(
            frame,
            "NO CAMERA — TEST PATTERN",
            (20, Config.FRAME_HEIGHT // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"VTOL GCS  {time.strftime('%H:%M:%S')}",
            (20, Config.FRAME_HEIGHT // 2 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (100, 100, 100),
            1,
            cv2.LINE_AA,
        )
        return frame

    # ── Camera open with retry ─────────────────────────────────────────────────
    def _open_camera(self) -> cv2.VideoCapture | None:
        logger.info(f"Opening camera index {Config.CAMERA_INDEX}…")
        cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        if not cap.isOpened():
            logger.warning(
                f"Camera {Config.CAMERA_INDEX} not available. "
                "Streaming test pattern."
            )
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  Config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          Config.FPS)
        logger.info(
            f"Camera opened: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
            f"@ {int(cap.get(cv2.CAP_PROP_FPS))} fps"
        )
        return cap

    # ── Push frame to WebRTC queue ─────────────────────────────────────────────
    def _push_frame(self, frame: np.ndarray):
        # Drop stale frame to keep latency low
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except Exception:
                pass
        try:
            self.frame_queue.put_nowait(frame)
        except Exception:
            pass

    # ── Push vision data to Autonomy queue ────────────────────────────────────
    def _push_vision_data(self, detections: list):
        data = {
            "obstacle_detected": len(detections) > 0,
            "detections": detections,
        }
        if not self.vision_data_queue.full():
            try:
                self.vision_data_queue.put_nowait(data)
            except Exception:
                pass

    # ── Main run loop ─────────────────────────────────────────────────────────
    def run(self):
        self.running = True
        logger.info("VisionNode started")

        cap = self._open_camera()
        use_test_pattern = cap is None
        frame_interval = 1.0 / Config.FPS

        consecutive_failures = 0

        while self.running:
            t0 = time.monotonic()

            if use_test_pattern:
                # ── Synthetic frame ──────────────────────────────────────────
                frame = self._make_test_frame()
                self._push_frame(frame)
                self._push_vision_data([])
            else:
                # ── Real camera ──────────────────────────────────────────────
                ret, frame = cap.read()
                if not ret:
                    consecutive_failures += 1
                    logger.warning(
                        f"Frame grab failed ({consecutive_failures}). "
                        "Switching to test pattern…"
                    )
                    if consecutive_failures > 10:
                        cap.release()
                        cap = None
                        use_test_pattern = True
                    time.sleep(0.1)
                    continue

                consecutive_failures = 0

                # Object detection
                detections = self.detector.detect(frame)
                self._push_vision_data(detections)

                # Draw bounding boxes
                for det in detections:
                    bbox = det["bbox"]
                    cv2.rectangle(
                        frame,
                        (bbox[0], bbox[1]),
                        (bbox[2], bbox[3]),
                        (0, 0, 255),
                        2,
                    )

                self._push_frame(frame)

            # Throttle to target FPS
            elapsed = time.monotonic() - t0
            sleep_t = max(0.0, frame_interval - elapsed)
            time.sleep(sleep_t)

        if cap:
            cap.release()
        logger.info("VisionNode stopped")


def run_vision_node(
    frame_queue: multiprocessing.Queue,
    vision_data_queue: multiprocessing.Queue,
):
    node = VisionNode(frame_queue, vision_data_queue)
    node.run()
