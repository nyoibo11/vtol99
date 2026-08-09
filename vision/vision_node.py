from __future__ import annotations
import cv2
import time
import logging
import multiprocessing
from config.config import Config
from vision.object_detector import ObjectDetector

logger = logging.getLogger(__name__)

class VisionNode:
    def __init__(self, frame_queue: multiprocessing.Queue, vision_data_queue: multiprocessing.Queue):
        self.frame_queue = frame_queue
        self.vision_data_queue = vision_data_queue
        self.running = False
        self.detector = ObjectDetector()

    def run(self):
        self.running = True
        logger.info(f"Vision Node starting on camera index {Config.CAMERA_INDEX}")
        
        # In a real scenario on Raspberry Pi with PiCamera or GStreamer:
        # cap = cv2.VideoCapture("nvarguscamerasrc ! ... ! appsink", cv2.CAP_GSTREAMER)
        # For now, we fallback to standard V4L2
        cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        
        if not cap.isOpened():
            logger.error("Failed to open camera.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, Config.FPS)

        while self.running:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to grab frame")
                time.sleep(0.1)
                continue

            # Run Object Detection (Placeholder)
            detections = self.detector.detect(frame)
            
            vision_data = {
                "obstacle_detected": len(detections) > 0,
                "detections": detections
            }
            
            # Send vision data to autonomy engine
            if not self.vision_data_queue.full():
                self.vision_data_queue.put(vision_data)

            # Draw bounding boxes (if any) before sending to WebRTC
            for det in detections:
                bbox = det['bbox']
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 0, 255), 2)
            
            # Send frame to WebRTC server node
            # To avoid pickling large numpy arrays constantly, we encode to JPEG first, 
            # or just pass the raw bytes. We'll pass raw numpy for simplicity here, 
            # but in production, shared memory (multiprocessing.shared_memory) is better.
            # Drop old frame if queue is full to keep stream low-latency
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()  # discard stale frame
                except Exception:
                    pass
            self.frame_queue.put(frame)
                
            # Throttle to avoid burning CPU 100%
            time.sleep(1.0 / Config.FPS)

        cap.release()

def run_vision_node(frame_queue: multiprocessing.Queue, vision_data_queue: multiprocessing.Queue):
    node = VisionNode(frame_queue, vision_data_queue)
    node.run()
