import numpy as np

class ObjectDetector:
    """
    Dummy Object Detector placeholder.
    Will be replaced by a real model (e.g., YOLO, TFLite, TensorRT) in the future.
    """
    def __init__(self):
        self.model_loaded = True
        
    def detect(self, frame: np.ndarray):
        """
        Takes a frame and returns a list of detected objects.
        For now, returns an empty list or a simulated obstacle.
        """
        detections = []
        
        # Simulate an obstacle detection occasionally for testing logic
        # (Commented out by default to avoid random obstacles in real flight)
        # if np.random.rand() > 0.95:
        #     detections.append({
        #         "class": "obstacle",
        #         "bbox": [100, 100, 200, 200],
        #         "confidence": 0.9
        #     })
            
        return detections
