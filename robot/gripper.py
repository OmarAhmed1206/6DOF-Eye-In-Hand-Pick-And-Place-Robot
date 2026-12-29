"""
Gripper Control — Handles J6.

The gripper is completely separate from the 5-DOF spatial kinematic chain.
Commands are sent directly via the serial controller.
"""

from .servo_config import GRIPPER_CONFIG

class Gripper:
    def __init__(self, serial_controller):
        self.serial = serial_controller
        self._is_open = None

    def open(self) -> bool:
        """Commands the gripper to open."""
        success = self.serial.grip_open()
        if success:
            self._is_open = True
        return success

    def close(self) -> bool:
        """Commands the gripper to close."""
        success = self.serial.grip_close()
        if success:
            self._is_open = False
        return success

    def is_open(self) -> bool:
        """Returns the last known state of the gripper, or None if unknown."""
        return self._is_open
