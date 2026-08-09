import multiprocessing
import logging
import time

from drone.drone_node import run_drone_node
from autonomy.state_machine import run_autonomy_node
from vision.vision_node import run_vision_node
from api.server_node import run_server_node

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if __name__ == '__main__':
    logger.info("Starting VTOL Backend System...")

    # Set up Multiprocessing Queues for Inter-Process Communication
    command_queue = multiprocessing.Queue(maxsize=50)
    telemetry_queue = multiprocessing.Queue(maxsize=50)
    vision_data_queue = multiprocessing.Queue(maxsize=50)
    
    # Frame queue for WebRTC. Needs a smaller maxsize to prevent massive memory usage.
    frame_queue = multiprocessing.Queue(maxsize=2)

    # Define Processes
    processes = [
        multiprocessing.Process(target=run_drone_node, args=(command_queue, telemetry_queue), name="DroneNode"),
        multiprocessing.Process(target=run_vision_node, args=(frame_queue, vision_data_queue), name="VisionNode"),
        multiprocessing.Process(target=run_autonomy_node, args=(command_queue, telemetry_queue, vision_data_queue), name="AutonomyNode"),
        multiprocessing.Process(target=run_server_node, args=(command_queue, telemetry_queue, frame_queue), name="APIServerNode")
    ]

    # Start all processes
    for p in processes:
        p.start()
        logger.info(f"Started Process: {p.name} (PID: {p.pid})")

    try:
        # Keep main thread alive
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Shutting down processes...")
        for p in processes:
            p.terminate()
            p.join()
        logger.info("System shutdown complete.")
