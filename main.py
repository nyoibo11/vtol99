"""
VTOL Autonomous Backend - Main Entry Point
==========================================
Spawns 4 independent processes:
  1. DroneNode    - MAVLink/PX4 communication (Serial)
  2. VisionNode   - Camera capture + Object Detection (Placeholder)
  3. AutonomyNode - State machine / mission logic
  4. APIServer    - FastAPI + WebSocket + WebRTC

Requires Python 3.13+
"""
from __future__ import annotations
import multiprocessing

import logging
import signal
import sys
import time

from drone.drone_node import run_drone_node
from autonomy.state_machine import run_autonomy_node
from vision.vision_node import run_vision_node
from api.server_node import run_server_node

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(processName)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 50)
    logger.info("  VTOL Autonomous Backend Starting (Python 3.13)")
    logger.info("=" * 50)

    # -------------------------------------------------------
    # Inter-Process Communication Queues
    # -------------------------------------------------------
    command_queue   = multiprocessing.Queue(maxsize=50)   # Frontend/Autonomy -> DroneNode
    telemetry_queue = multiprocessing.Queue(maxsize=50)   # DroneNode -> API/Autonomy
    vision_data_q   = multiprocessing.Queue(maxsize=50)   # VisionNode -> AutonomyNode
    # Frame queue: keep small (maxsize=2) to avoid memory bloat, vision node will drop stale frames
    frame_queue     = multiprocessing.Queue(maxsize=2)    # VisionNode -> APIServer (WebRTC)

    stop_event = multiprocessing.Event()

    # -------------------------------------------------------
    # Process Definitions
    # -------------------------------------------------------
    processes = [
        multiprocessing.Process(
            target=run_drone_node,
            args=(command_queue, telemetry_queue, stop_event),
            name="DroneNode",
            daemon=False
        ),
        multiprocessing.Process(
            target=run_vision_node,
            args=(frame_queue, vision_data_q),
            name="VisionNode",
            daemon=True  # Vision can be daemon; it holds no critical state
        ),
        multiprocessing.Process(
            target=run_autonomy_node,
            args=(command_queue, telemetry_queue, vision_data_q),
            name="AutonomyNode",
            daemon=False
        ),
        multiprocessing.Process(
            target=run_server_node,
            args=(command_queue, telemetry_queue, frame_queue),
            name="APIServer",
            daemon=False
        ),
    ]

    # -------------------------------------------------------
    # Start all processes
    # -------------------------------------------------------
    for p in processes:
        p.start()
        logger.info(f"  ✓ Started {p.name} (PID: {p.pid})")

    logger.info("-" * 50)
    logger.info("  All systems online. Press Ctrl+C to shutdown.")
    logger.info("-" * 50)

    # -------------------------------------------------------
    # Graceful shutdown handler
    # -------------------------------------------------------
    def shutdown(signum, frame):
        logger.info("\nShutdown signal received. Terminating processes...")
        stop_event.set()
        for p in processes:
            if p.is_alive():
                p.terminate()
        for p in processes:
            p.join(timeout=5)
            if p.is_alive():
                logger.warning(f"  Force killing {p.name}...")
                p.kill()
        logger.info("  System shutdown complete.")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Keep main process alive and monitor children
    while True:
        for p in processes:
            if not p.is_alive() and not p.daemon and p.exitcode is not None:
                logger.error(
                    f"  ✗ Process {p.name} exited unexpectedly "
                    f"(exitcode={p.exitcode}). "
                    "Check logs above for the root cause."
                )
        time.sleep(5)


if __name__ == '__main__':
    # Required on Windows for multiprocessing; harmless on Linux
    multiprocessing.set_start_method('spawn', force=True)
    main()
