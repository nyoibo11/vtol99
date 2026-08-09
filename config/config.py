import os

class Config:
    # Drone Connection (PX4 via PyMAVLink)
    # Default to serial connection, usually /dev/ttyAMA0 or /dev/ttyUSB0 on Raspberry Pi
    MAVLINK_CONNECTION_STRING = os.getenv("MAVLINK_CONNECTION_STRING", "/dev/ttyUSB0")
    MAVLINK_BAUDRATE = int(os.getenv("MAVLINK_BAUDRATE", 57600))
    
    # API & WebRTC
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", 8000))
    
    # Vision
    CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", 0))
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS = 30
    
    # Autonomy Thresholds
    OBSTACLE_AVOIDANCE_THRESHOLD_METERS = 3.0
    TAKEOFF_ALTITUDE = 5.0
