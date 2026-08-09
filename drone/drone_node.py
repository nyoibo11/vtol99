from __future__ import annotations
import time
import multiprocessing
import logging
from config.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Lazy import pymavlink so missing `serial` is caught gracefully ─────────────
try:
    from pymavlink import mavutil
    _MAVLINK_AVAILABLE = True
except ImportError as _e:
    logger.error(f"pymavlink import failed: {_e}. Install: pip install pymavlink pyserial")
    _MAVLINK_AVAILABLE = False


class DroneNode:
    """
    DroneNode manages the MAVLink connection to the PX4 flight controller.
    Runs in a dedicated process.

    If the serial port is unavailable (e.g. PX4 not connected) the node
    waits and retries rather than crashing the process, so main.py does not
    spam error messages.
    """

    RECONNECT_DELAY = 5.0   # seconds between reconnect attempts
    HEARTBEAT_TIMEOUT = 10  # seconds to wait for initial heartbeat

    def __init__(
        self,
        command_queue: multiprocessing.Queue,
        telemetry_queues: list,  # list[multiprocessing.Queue] — broadcast ke semua consumer
        stop_event: multiprocessing.Event | None = None,
    ):
        self.command_queue   = command_queue
        # Selalu simpan sebagai list agar broadcast mudah
        self.telemetry_queues = telemetry_queues if isinstance(telemetry_queues, list) else [telemetry_queues]
        self.stop_event      = stop_event
        self.master          = None
        self.connected       = False

    # ── Connection ─────────────────────────────────────────────────────────────
    def connect(self) -> bool:
        """Attempt to connect to PX4. Returns True on success, False on failure."""
        if not _MAVLINK_AVAILABLE:
            return False

        logger.info(
            f"Connecting to PX4 on {Config.MAVLINK_CONNECTION_STRING} "
            f"at {Config.MAVLINK_BAUDRATE} baud…"
        )
        try:
            self.master = mavutil.mavlink_connection(
                Config.MAVLINK_CONNECTION_STRING,
                baud=Config.MAVLINK_BAUDRATE,
            )
            # wait_heartbeat blocks; use a timeout so we don't hang forever
            self.master.wait_heartbeat(timeout=self.HEARTBEAT_TIMEOUT)
            logger.info(
                "Heartbeat received from system=%u component=%u",
                self.master.target_system,
                self.master.target_component,
            )
            self.connected = True
            return True
        except Exception as exc:
            logger.warning(f"PX4 connection failed: {exc}")
            if self.master:
                try:
                    self.master.close()
                except Exception:
                    pass
            self.master    = None
            self.connected = False
            return False

    # ── Telemetry ──────────────────────────────────────────────────────────────
    def read_telemetry(self):
        if not self.master:
            return
        try:
            msg = self.master.recv_match(
                type=["GLOBAL_POSITION_INT", "ATTITUDE", "BATTERY_STATUS"],
                blocking=False,
            )
        except Exception as exc:
            logger.warning(f"MAVLink recv error: {exc}")
            self.connected = False
            return

        if not msg:
            return

        data: dict = {}
        mtype = msg.get_type()
        if mtype == "GLOBAL_POSITION_INT":
            data["lat"] = msg.lat / 1e7
            data["lon"] = msg.lon / 1e7
            data["alt"] = msg.alt / 1000.0       # mm → m
        elif mtype == "BATTERY_STATUS":
            # voltages[0] is in mV; 65535 = invalid
            v = msg.voltages[0]
            if v != 65535:
                data["battery"] = v / 1000.0     # mV → V
        elif mtype == "ATTITUDE":
            data["roll"]  = msg.roll
            data["pitch"] = msg.pitch
            data["yaw"]   = msg.yaw

        if data:
            # Broadcast ke semua queue (APIServer + AutonomyNode masing-masing dapat copy)
            for q in self.telemetry_queues:
                if not q.full():
                    q.put(data)

    # ── Commands ───────────────────────────────────────────────────────────────
    def handle_commands(self):
        if self.command_queue.empty() or not self.master:
            return

        cmd    = self.command_queue.get_nowait()
        action = cmd.get("action", "")
        logger.info(f"Drone command received: {cmd}")

        try:
            if action == "ARM":
                self.master.mav.command_long_send(
                    self.master.target_system, self.master.target_component,
                    mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                    1, 0, 0, 0, 0, 0, 0,
                )
            elif action == "DISARM":
                self.master.mav.command_long_send(
                    self.master.target_system, self.master.target_component,
                    mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                    0, 0, 0, 0, 0, 0, 0,
                )
            elif action == "TAKEOFF":
                altitude = cmd.get("altitude", Config.TAKEOFF_ALTITUDE)
                self.master.mav.command_long_send(
                    self.master.target_system, self.master.target_component,
                    mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0,
                    0, 0, 0, 0, 0, 0, altitude,
                )
            elif action == "LAND":
                self.master.mav.command_long_send(
                    self.master.target_system, self.master.target_component,
                    mavutil.mavlink.MAV_CMD_NAV_LAND, 0,
                    0, 0, 0, 0, 0, 0, 0,
                )
            else:
                logger.warning(f"Unknown command action: {action}")
        except Exception as exc:
            logger.error(f"Failed to send MAVLink command: {exc}")

    # ── Main loop ──────────────────────────────────────────────────────────────
    def run(self):
        logger.info("DroneNode started. Will retry connection every "
                    f"{self.RECONNECT_DELAY}s if PX4 is unavailable.")

        while True:
            # ── Stop signal check ──────────────────────────────────────────
            if self.stop_event and self.stop_event.is_set():
                logger.info("DroneNode received stop signal. Exiting.")
                break

            # ── Try to connect if not connected ────────────────────────────
            if not self.connected:
                success = self.connect()
                if not success:
                    logger.info(
                        f"PX4 unavailable — retrying in {self.RECONNECT_DELAY}s…"
                    )
                    # Sleep in small chunks so stop_event is checked promptly
                    deadline = time.monotonic() + self.RECONNECT_DELAY
                    while time.monotonic() < deadline:
                        if self.stop_event and self.stop_event.is_set():
                            return
                        time.sleep(0.5)
                    continue

            # ── Normal operation ───────────────────────────────────────────
            self.read_telemetry()
            self.handle_commands()
            time.sleep(0.01)   # ~100 Hz


def run_drone_node(
    command_queue: multiprocessing.Queue,
    telemetry_queues: list,  # list[multiprocessing.Queue]
    stop_event: multiprocessing.Event | None = None,
):
    node = DroneNode(command_queue, telemetry_queues, stop_event)
    node.run()
