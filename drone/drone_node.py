from __future__ import annotations
import time
import multiprocessing
import logging
from pymavlink import mavutil
from config.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DroneNode:
    """
    DroneNode runs in a separate process or thread.
    It manages the MAVLink connection to the PX4 flight controller.
    """
    def __init__(self, command_queue: multiprocessing.Queue, telemetry_queue: multiprocessing.Queue, stop_event: multiprocessing.Event | None = None):
        self.command_queue = command_queue
        self.telemetry_queue = telemetry_queue
        self.master = None
        self.running = False
        self.stop_event = stop_event

    def connect(self):
        logger.info(f"Connecting to PX4 on {Config.MAVLINK_CONNECTION_STRING} at {Config.MAVLINK_BAUDRATE} baud...")
        self.master = mavutil.mavlink_connection(
            Config.MAVLINK_CONNECTION_STRING, 
            baud=Config.MAVLINK_BAUDRATE
        )
        self.master.wait_heartbeat()
        logger.info(f"Heartbeat received from system (system %u component %u)" % 
              (self.master.target_system, self.master.target_component))
        
    def read_telemetry(self):
        msg = self.master.recv_match(type=['GLOBAL_POSITION_INT', 'ATTITUDE', 'BATTERY_STATUS'], blocking=False)
        if not msg:
            return

        telemetry_data = {}
        if msg.get_type() == 'GLOBAL_POSITION_INT':
            telemetry_data['lat'] = msg.lat / 1e7
            telemetry_data['lon'] = msg.lon / 1e7
            telemetry_data['alt'] = msg.alt / 1000.0  # mm to meters
        elif msg.get_type() == 'BATTERY_STATUS':
            telemetry_data['battery'] = msg.voltages[0] / 1000.0 # mV to V
        elif msg.get_type() == 'ATTITUDE':
            telemetry_data['roll'] = msg.roll
            telemetry_data['pitch'] = msg.pitch
            telemetry_data['yaw'] = msg.yaw

        if telemetry_data and not self.telemetry_queue.full():
            # Update telemetry to the rest of the system
            self.telemetry_queue.put(telemetry_data)

    def handle_commands(self):
        if self.command_queue.empty():
            return
            
        cmd = self.command_queue.get()
        logger.info(f"Drone Node received command: {cmd}")
        
        # Parse command and send via PyMAVLink (PX4 compatible)
        action = cmd.get('action')
        if action == 'ARM':
            # PX4 uses MAV_CMD_COMPONENT_ARM_DISARM, not arducopter_arm()
            self.master.mav.command_long_send(
                self.master.target_system, self.master.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                1, 0, 0, 0, 0, 0, 0)  # param1=1 = ARM
        elif action == 'DISARM':
            self.master.mav.command_long_send(
                self.master.target_system, self.master.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                0, 0, 0, 0, 0, 0, 0)  # param1=0 = DISARM
        elif action == 'TAKEOFF':
            altitude = cmd.get('altitude', Config.TAKEOFF_ALTITUDE)
            self.master.mav.command_long_send(
                self.master.target_system, self.master.target_component,
                mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, altitude)
        elif action == 'LAND':
            self.master.mav.command_long_send(
                self.master.target_system, self.master.target_component,
                mavutil.mavlink.MAV_CMD_NAV_LAND, 0, 0, 0, 0, 0, 0, 0, 0)
        # Add more waypoint/velocity commands here as needed

    def run(self):
        self.running = True
        try:
            self.connect()
        except Exception as e:
            logger.error(f"Failed to connect to PX4: {e}")
            return

        while self.running:
            if self.stop_event and self.stop_event.is_set():
                logger.info("Drone Node received stop signal. Exiting.")
                break
            self.read_telemetry()
            self.handle_commands()
            time.sleep(0.01)  # 100Hz max loop rate

def run_drone_node(command_queue: multiprocessing.Queue, telemetry_queue: multiprocessing.Queue, stop_event: multiprocessing.Event | None = None):
    node = DroneNode(command_queue, telemetry_queue, stop_event)
    node.run()
