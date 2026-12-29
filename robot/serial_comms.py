"""
Serial Communication — Python to ESP32 protocol.

Handles connecting to the ESP32, sending commands, and reading responses.
Supports synchronous command-response flow with timeouts.
Also includes Python-side smooth motion interpolation.
"""

import math
import serial
import serial.tools.list_ports
import time
from .servo_config import SERIAL_BAUDRATE, SERIAL_TIMEOUT_S

class SerialController:
    def __init__(self, port=None, baudrate=SERIAL_BAUDRATE, timeout=SERIAL_TIMEOUT_S):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.conn = None

    def connect(self) -> bool:
        """
        Connects to the ESP32. If port is None, attempts to auto-detect.
        Sends a PING to verify communication.
        """
        if self.port is None:
            self.port = self._auto_detect_port()
            if self.port is None:
                print("Failed to auto-detect ESP32 port.")
                return False

        try:
            self.conn = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
            time.sleep(2.0)  # Wait for Arduino to reset upon serial connection
            
            # Clear any initial garbage
            if self.conn.in_waiting > 0:
                self.conn.read(self.conn.in_waiting)
                
            print(f"Connected to {self.port} at {self.baudrate} baud.")
            return self.ping()
        except Exception as e:
            print(f"Connection error: {e}")
            self.conn = None
            return False

    def _auto_detect_port(self):
        """Simple auto-detection of common serial ports (CH340, CP210x, etc.)"""
        ports = list(serial.tools.list_ports.comports())
        for p in ports:
            # You can add specific VID/PID matching here if needed.
            # For now, just return the first available port that isn't COM1 (usually hardware)
            if "COM1" not in p.device:
                return p.device
        if ports:
            return ports[0].device
        return None

    def disconnect(self):
        if self.conn and self.conn.is_open:
            self.conn.close()
            self.conn = None
            print("Disconnected.")

    def send_command(self, cmd: str) -> str:
        """
        Sends a command string and waits for a response ending in newline.
        """
        if not self.conn or not self.conn.is_open:
            return "ERR NOT_CONNECTED"
            
        full_cmd = cmd.strip() + "\n"
        self.conn.write(full_cmd.encode('ascii'))
        
        try:
            response = self.conn.readline().decode('ascii').strip()
            if not response:
                return "ERR TIMEOUT"
            return response
        except Exception as e:
            return f"ERR {e}"

    def ping(self) -> bool:
        """Sends PING, expects PONG."""
        res = self.send_command("PING")
        return res == "PONG"

    def home(self) -> bool:
        """Commands ESP32 to move all servos to home."""
        res = self.send_command("HOME")
        return res == "OK HOME"

    def grip_open(self) -> bool:
        """Commands ESP32 to open gripper."""
        res = self.send_command("GRIP OPEN")
        return res == "OK GRIP OPEN"

    def grip_close(self) -> bool:
        """Commands ESP32 to close gripper."""
        res = self.send_command("GRIP CLOSE")
        return res == "OK GRIP CLOSE"

    def stop(self) -> bool:
        """Emergency stop command."""
        res = self.send_command("STOP")
        return res == "OK STOP"

    def move_joints_pwm(self, pwm_dict: dict) -> bool:
        """
        Sends a coordinated MOVE command for specified joints.
        pwm_dict should be like {"J1": 1500, "J2": 1100, ...}
        """
        parts = ["MOVE"]
        for j in ["J1", "J2", "J3", "J4", "J5", "J6"]:
            if j in pwm_dict:
                parts.append(f"{j}:{pwm_dict[j]}")
                
        cmd = " ".join(parts)
        res = self.send_command(cmd)
        return res == "OK MOVE"


    def move_smooth(self, start_pwm: dict, end_pwm: dict, steps: int = 25, step_delay_ms: int = 20) -> bool:
        """
        Smooth S-curve (cosine) joint interpolation with jitter dampening.

        Provides continuous acceleration and deceleration to eliminate abrupt
        servo jerks, vibrations, and mechanical stress.

        Parameters
        ----------
        start_pwm, end_pwm : dict
            Dictionaries of starting and ending PWM values for the joints to move.
        steps : int
            Number of interpolation steps.
        step_delay_ms : int
            Delay between each step in milliseconds (default 20ms = 50 Hz).
        """
        joints = set(start_pwm.keys()).intersection(set(end_pwm.keys()))
        if not joints:
            return True

        # Check if any joint actually moves
        max_delta = max((abs(end_pwm[j] - start_pwm[j]) for j in joints), default=0)
        if max_delta == 0:
            return True

        last_sent = None
        for i in range(1, steps + 1):
            t = i / float(steps)
            # Smoothstep / Cosine S-curve easing: 0.5 * (1 - cos(pi * t))
            # Ensures zero acceleration and zero velocity at start and end
            s = 0.5 * (1.0 - math.cos(math.pi * t))
            interpolated = {}
            for j in joints:
                interpolated[j] = int(round(start_pwm[j] + s * (end_pwm[j] - start_pwm[j])))

            # Skip sending redundant identical commands during low-velocity intervals to prevent servo jitter
            if last_sent is not None and interpolated == last_sent and i < steps:
                time.sleep(step_delay_ms / 1000.0)
                continue

            success = self.move_joints_pwm(interpolated)
            if not success:
                return False
            last_sent = interpolated
            time.sleep(step_delay_ms / 1000.0)

        return True
