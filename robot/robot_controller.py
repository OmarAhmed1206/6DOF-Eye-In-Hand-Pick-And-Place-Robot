"""
Robot Controller — Master orchestrator for the 6-DOF arm.

Ties together kinematics, serial communication, and servo mapping.
"""

import time
import numpy as np
from .robot_kinematics import RobotKinematics
from .serial_comms import SerialController
from .servo_mapping import angles_to_pwm_all
from .gripper import Gripper


class RobotController:
    def __init__(self, port=None):
        self.kinematics = RobotKinematics()
        self.serial = SerialController(port=port)
        self.gripper = Gripper(self.serial)
        
        # Track the current assumed mathematical angles
        self.current_angles = np.zeros(5)

    def connect(self) -> bool:
        """Connects to the ESP32 and homes the robot."""
        if not self.serial.connect():
            return False
            
        print("Robot connected.")
        return self.home()

    def home(self) -> bool:
        """Sends the robot to its physical home position."""
        if not self.serial.home():
            print("Failed to home robot.")
            return False
            
        self.current_angles = np.zeros(5)
        print("Robot homed.")
        return True

    @staticmethod
    def j2_last_waypoint(current_angles, target_angles):
        """Hold J2 while the other arm joints first move toward the target."""
        waypoint = np.asarray(target_angles, dtype=float).copy()
        waypoint[1] = np.asarray(current_angles, dtype=float)[1]
        return waypoint

    def move_to_angles(
        self,
        angles_deg,
        smooth=True,
        steps=30,
        step_delay_ms=20,
        j2_last=False,
    ) -> bool:
        """
        Move the arm to specific joint angles.
        """
        angles_deg = np.asarray(angles_deg, dtype=float)

        if angles_deg.shape != (5,):
            print("Error: expected 5 joint angles [J1, J2, J3, J4, J5].")
            return False

        limits = self.kinematics.joint_limits
        below = angles_deg < limits[:, 0]
        above = angles_deg > limits[:, 1]
        if np.any(below | above):
            bad = []
            for idx, out_of_range in enumerate(below | above):
                if out_of_range:
                    bad.append(
                        f"J{idx + 1}={angles_deg[idx]:.2f} deg "
                        f"(allowed {limits[idx, 0]:.2f} to {limits[idx, 1]:.2f})"
                    )
            print("Error: target angle outside calibrated joint limits: " + "; ".join(bad))
            return False
        
        # 1. Convert target angles to PWM
        try:
            target_pwm = angles_to_pwm_all(angles_deg)
        except Exception as e:
            print(f"Error converting angles to PWM: {e}")
            return False

        # 2. Convert current angles to PWM
        current_pwm = angles_to_pwm_all(self.current_angles)

        # 3. Move. The J2-last sequence shortens the load arm before asking
        # the shoulder servo to carry the target position.
        if not j2_last:
            if smooth:
                success = self.serial.move_smooth(
                    current_pwm, target_pwm, steps, step_delay_ms
                )
            else:
                success = self.serial.move_joints_pwm(target_pwm)
            if success:
                self.current_angles = angles_deg.copy()
            return success

        waypoint_angles = self.j2_last_waypoint(self.current_angles, angles_deg)
        waypoint_pwm = angles_to_pwm_all(waypoint_angles)
        first_steps = max(1, steps // 2)
        second_steps = max(1, steps - first_steps)

        if smooth:
            success = self.serial.move_smooth(
                current_pwm, waypoint_pwm, first_steps, step_delay_ms
            )
        else:
            success = self.serial.move_joints_pwm(waypoint_pwm)
        if not success:
            return False
        self.current_angles = waypoint_angles

        if smooth:
            success = self.serial.move_smooth(
                waypoint_pwm, target_pwm, second_steps, step_delay_ms
            )
        else:
            success = self.serial.move_joints_pwm(target_pwm)
        if success:
            self.current_angles = angles_deg.copy()
        return success

    def move_to_xyz(self, x, y, z, smooth=True) -> bool:
        """
        Move the arm to a target [X, Y, Z] coordinate.
        """
        target = [x, y, z]
        
        # 1. Pre-check reachability
        ws = self.kinematics.workspace_check(target)
        if not ws["reachable"]:
            print(f"ERROR: Target {target} is unreachable. "
                  f"(Dist: {ws['target_dist_mm']:.1f}mm, Max Reach: {ws['max_reach_mm']:.1f}mm)")
            return False

        # 2. Calculate IK (biased towards current configuration)
        ik = self.kinematics.inverse(
            target, 
            initial_guess_deg=self.current_angles,
            prefer_current=True,
            max_position_error_mm=2.0
        )
        
        if not ik["success"]:
            print(f"ERROR: IK failed. {ik['message']}")
            return False
            
        # 3. Move
        return self.move_to_angles(ik["angles_deg"], smooth=smooth)

    def pick(self, x, y, z, approach_offset_z=50.0) -> bool:
        """
        High-level sequence to pick an object.
        1. Open gripper
        2. Move above object
        3. Move down to object
        4. Close gripper
        5. Move back up
        """
        print(f"Picking at [{x}, {y}, {z}]...")
        self.gripper.open()
        time.sleep(0.5)
        
        # Move above
        if not self.move_to_xyz(x, y, z + approach_offset_z):
            return False
            
        # Move down
        if not self.move_to_xyz(x, y, z):
            return False
            
        self.gripper.close()
        time.sleep(0.5)
        
        # Move up
        return self.move_to_xyz(x, y, z + approach_offset_z)

    def place(self, x, y, z, approach_offset_z=50.0) -> bool:
        """
        High-level sequence to place an object.
        """
        print(f"Placing at [{x}, {y}, {z}]...")
        
        # Move above
        if not self.move_to_xyz(x, y, z + approach_offset_z):
            return False
            
        # Move down
        if not self.move_to_xyz(x, y, z):
            return False
            
        self.gripper.open()
        time.sleep(0.5)
        
        # Move up
        return self.move_to_xyz(x, y, z + approach_offset_z)

    def pick_and_return_home(self, x, y, z, approach_offset_z=50.0) -> bool:
        """Pick an object, retreat, return home, then release the gripper.

        A successful result confirms that every command was accepted. The
        hardware has no force or object-presence sensor, so it cannot prove
        that the object is physically secured between the gripper fingers.
        """
        print(f"Picking and returning home from [{x:.1f}, {y:.1f}, {z:.1f}]...")
        if not self.gripper.open():
            print("ERROR: Could not open gripper before pickup.")
            return False
        time.sleep(0.5)

        if not self.move_to_xyz(x, y, z + approach_offset_z):
            return False
        if not self.move_to_xyz(x, y, z):
            return False
        if not self.gripper.close():
            print("ERROR: Could not close gripper.")
            return False
        time.sleep(0.5)
        if not self.move_to_xyz(x, y, z + approach_offset_z):
            return False

        if not self.home():
            return False
        if not self.gripper.open():
            print("ERROR: Robot reached home but could not open gripper.")
            return False

        print("Pick sequence completed: robot is home and gripper is open.")
        return True

    def stop(self):
        self.serial.stop()
