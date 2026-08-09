"""
VTOL Autonomous Backend - Main Entry Point
==========================================
Spawns 4 independent processes:
  1. DroneNode    - MAVLink/PX4 communication (Serial)
  2. VisionNode   - Camera capture + Object Detection (Placeholder)
  3. AutonomyNode - State machine / mission logic
  4. APIServer    - FastAPI + WebSocket + WebRTC

Fault Tolerance Design:
  - Setiap process berjalan INDEPENDEN. Crash di satu process tidak
    menghentikan process lain (kecuali AutonomyNode crash = misi berhenti,
    tapi drone tetap di posisi terakhir karena PX4 hold mode).
  - Non-daemon processes (DroneNode, AutonomyNode, APIServer) akan
    di-restart otomatis jika crash, maksimal MAX_RESTARTS kali.
  - VisionNode (daemon) tidak di-restart — jika crash, sistem
    streaming ke test pattern secara otomatis.
  - Telemetri menggunakan 2 queue terpisah (APIServer & Autonomy)
    agar tidak saling "memakan" data satu sama lain.

Requires Python 3.13+
"""
from __future__ import annotations

import logging
import multiprocessing
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Callable

from drone.drone_node import run_drone_node
from autonomy.state_machine import run_autonomy_node
from vision.vision_node import run_vision_node
from api.server_node import run_server_node

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(processName)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Berapa kali process boleh di-restart sebelum menyerah
MAX_RESTARTS = 5
RESTART_DELAY = 3.0  # detik sebelum restart

def _run_with_sigint_ignored(target: Callable, *args):
    """
    Wrapper untuk menjalankan target function di child process.
    Mengabaikan SIGINT (Ctrl+C) agar hanya parent process yang menangani shutdown,
    mencegah traceback yang bising saat aplikasi dihentikan.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    target(*args)



@dataclass
class ManagedProcess:
    """
    Wrapper untuk sebuah multiprocessing.Process dengan kemampuan restart otomatis.
    """
    name: str
    target: Callable
    args: tuple
    daemon: bool = False
    restartable: bool = True        # False = tidak di-restart jika crash
    restart_count: int = field(default=0, init=False)
    process: multiprocessing.Process = field(default=None, init=False)

    def spawn(self) -> None:
        self.process = multiprocessing.Process(
            target=_run_with_sigint_ignored,
            args=(self.target,) + self.args,
            name=self.name,
            daemon=self.daemon,
        )
        self.process.start()
        logger.info(f"  ✓ [{self.name}] started (PID: {self.process.pid})")

    @property
    def is_alive(self) -> bool:
        return self.process is not None and self.process.is_alive()

    def try_restart(self) -> bool:
        """
        Coba restart process jika sudah mati dan masih dalam batas MAX_RESTARTS.
        Return True jika berhasil di-restart.
        """
        if not self.restartable:
            return False
        if self.restart_count >= MAX_RESTARTS:
            logger.critical(
                f"  ✗ [{self.name}] sudah crash {self.restart_count}x. "
                "Tidak akan di-restart lagi."
            )
            return False

        self.restart_count += 1
        logger.warning(
            f"  ↻ [{self.name}] crash (exitcode={self.process.exitcode}). "
            f"Restarting ({self.restart_count}/{MAX_RESTARTS}) "
            f"in {RESTART_DELAY}s..."
        )
        time.sleep(RESTART_DELAY)
        self.spawn()
        return True


def main():
    logger.info("=" * 54)
    logger.info("  VTOL Autonomous Backend (Python 3.13)")
    logger.info("  Fault-Tolerant Multiprocessing Architecture")
    logger.info("=" * 54)

    # -------------------------------------------------------
    # Inter-Process Communication Queues
    # -------------------------------------------------------
    command_queue = multiprocessing.Queue(maxsize=50)
    # PENTING: 2 queue telemetri terpisah untuk mencegah data
    # "dicuri" antar consumer (APIServer vs AutonomyNode)
    telemetry_for_api      = multiprocessing.Queue(maxsize=50)
    telemetry_for_autonomy = multiprocessing.Queue(maxsize=50)

    vision_data_q = multiprocessing.Queue(maxsize=50)
    # Frame queue kecil (maxsize=2) agar WebRTC selalu dapat frame terbaru
    frame_queue   = multiprocessing.Queue(maxsize=2)

    stop_event = multiprocessing.Event()

    # -------------------------------------------------------
    # Managed Processes
    # -------------------------------------------------------
    managed: list[ManagedProcess] = [
        ManagedProcess(
            name="DroneNode",
            target=run_drone_node,
            # DroneNode kini menerima LIST queue agar bisa broadcast telemetri
            args=(command_queue, [telemetry_for_api, telemetry_for_autonomy], stop_event),
            daemon=False,
            restartable=True,
        ),
        ManagedProcess(
            name="VisionNode",
            target=run_vision_node,
            args=(frame_queue, vision_data_q),
            daemon=True,       # daemon=True, tidak perlu restart (punya test pattern fallback)
            restartable=False,
        ),
        ManagedProcess(
            name="AutonomyNode",
            target=run_autonomy_node,
            args=(command_queue, telemetry_for_autonomy, vision_data_q),
            daemon=False,
            restartable=True,
        ),
        ManagedProcess(
            name="APIServer",
            target=run_server_node,
            args=(command_queue, telemetry_for_api, frame_queue),
            daemon=False,
            restartable=True,
        ),
    ]

    # -------------------------------------------------------
    # Start all processes
    # -------------------------------------------------------
    for mp in managed:
        mp.spawn()

    logger.info("-" * 54)
    logger.info("  All systems online. Press Ctrl+C to shutdown.")
    logger.info(f"  Auto-restart enabled: max {MAX_RESTARTS} restarts per process")
    logger.info("-" * 54)

    # -------------------------------------------------------
    # Graceful shutdown handler
    # -------------------------------------------------------
    def shutdown(signum, frame):
        logger.info("\nShutdown signal received. Stopping all processes...")
        stop_event.set()
        for mp in managed:
            if mp.is_alive:
                mp.process.terminate()
        for mp in managed:
            mp.process.join(timeout=5)
            if mp.is_alive:
                logger.warning(f"  Force killing {mp.name}...")
                mp.process.kill()
        logger.info("  System shutdown complete.")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # -------------------------------------------------------
    # Main watchdog loop — monitor & auto-restart processes
    # -------------------------------------------------------
    while True:
        if stop_event.is_set():
            break

        for mp in managed:
            if mp.daemon:
                # Daemon process — kita tidak pantau (VisionNode punya fallback sendiri)
                continue
            if not mp.is_alive and mp.process.exitcode is not None:
                # Process sudah mati
                restarted = mp.try_restart()
                if not restarted and mp.restart_count >= MAX_RESTARTS:
                    logger.critical(
                        f"  [CRITICAL] {mp.name} tidak dapat di-restart. "
                        "Sistem masih berjalan sebagian."
                    )

        time.sleep(5)


if __name__ == "__main__":
    # Required on Windows for multiprocessing; harmless on Linux
    multiprocessing.set_start_method("spawn", force=True)
    main()
