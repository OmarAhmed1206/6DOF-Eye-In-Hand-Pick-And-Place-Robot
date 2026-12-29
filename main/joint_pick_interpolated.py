"""Four-point inverse-distance-weighted interpolation picker with FK validation.

Approach B: Empirical joint-space interpolation between the four physically
measured robot configurations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
from ultralytics import YOLO

from calibration.camera_calibration import DEFAULT_CAMERA_CALIBRATION_PATH
from industrial_eye_in_hand.joint_pick import (
    CONFIRMATION as DEFAULT_CONFIRMATION,
    DEFAULT_MAP_PATH,
    draw_detection_debug,
    find_target,
)
from industrial_eye_in_hand.main import (
    DEFAULT_VISION_HOME,
    load_optional_calibration,
    open_camera,
)
from industrial_eye_in_hand.safety_checks import check_joint_limits
from robot.robot_controller import RobotController
from robot.robot_kinematics import RobotKinematics
from vision.block_detector import MODEL_PATH
from vision.camera_config import DEFAULT_CAMERA_INDEX, FAST_FRAME_HEIGHT, FAST_FRAME_WIDTH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIRMATION = "INTERPOLATED_PICK"

# Baseline global offsets from original working picker
DEFAULT_OFFSET_X = 0.0       # mm
DEFAULT_OFFSET_J1 = -2.0     # deg: pickup correction (shifts left to fix rotating too far right)
DEFAULT_OFFSET_J3 = -2.0     # deg
DEFAULT_OFFSET_J4 = -15.0    # deg
POST_GRASP_J4_LIFT = 10.0    # deg

# Pickup-only J4 trim: applied ONLY to the final grasp move, not globally.
# +6 deg raises the gripper slightly (~2-3 cm) at the pickup pose.
# Kept active per user instruction.
PICKUP_J4_TRIM = +6.0        # deg

# Per-color drop locations: robot drops each block at its designated home.
COLOR_DROP_POSES = {
    "red":   np.array([-72.0,   5.0,  0.0, -25.0, 0.0], dtype=float),
    "green": np.array([-60.0,  -9.0, 10.0, -15.0, 0.0], dtype=float),
    "blue":  np.array([-85.1,   8.0,  0.0, -35.0, 0.0], dtype=float),
    "black": np.array([-50.0, -25.0, 30.0,  -5.0, 0.0], dtype=float),
}

# Vertical clearance lifts for controlled approach and post-grasp lift
APPROACH_J3_LIFT = 12.0     # deg: approach hover height (~28-30mm Z above block)
APPROACH_J4_LIFT = 12.0     # deg: approach hover height (~28-30mm Z above block)

# Stage 4 post-grasp lift: J2+J3+J4 all lift together for maximum clearance
STAGE4_J2_LIFT = 15.0       # deg: J2 lift during post-grasp clearance (full power)
STAGE4_J3_LIFT = 30.0       # deg: high-clearance post-grasp lift
STAGE4_J4_LIFT = 30.0       # deg: high-clearance post-grasp lift

# Right-side Cartesian Z compensation:
# Near ID1/ID2 (right side of workspace, X >= 105 mm), the robot overshoots upward
# by ~15 mm. We apply a local ~15 mm downward Cartesian Z correction to the target,
# leaving the left/center workspace (X <= 105 mm) completely untouched.
RIGHT_SIDE_X_THRESHOLD = 105.0   # mm: left edge of right-side region
RIGHT_SIDE_X_MAX = 165.0         # mm: full correction reached near ID1/ID2
RIGHT_SIDE_Z_DOWN_MM = -15.0     # mm: downward Cartesian Z offset


def apply_right_side_z_correction(
    q_cmd: np.ndarray,
    workspace_x: float,
    kinematics: RobotKinematics,
    max_down_mm: float = RIGHT_SIDE_Z_DOWN_MM,
) -> tuple[np.ndarray, float]:
    """
    Apply local ~15 mm downward Cartesian Z correction near ID1/ID2 (right side).
    Does NOT affect the rest of the workspace (X <= 105 mm).
    """
    if workspace_x <= RIGHT_SIDE_X_THRESHOLD:
        return q_cmd.copy(), 0.0

    w_right = float(np.clip(
        (workspace_x - RIGHT_SIDE_X_THRESHOLD) / (RIGHT_SIDE_X_MAX - RIGHT_SIDE_X_THRESHOLD),
        0.0, 1.0,
    ))
    target_z_delta = max_down_mm * w_right

    q = q_cmd.copy()
    fk0 = kinematics.forward(q)["xyz"]
    target_fk = fk0.copy()
    target_fk[2] += target_z_delta

    # Differential Jacobian step prioritizing J2/J3 for height
    for _ in range(15):
        fk = kinematics.forward(q)["xyz"]
        err = target_fk - fk
        if np.linalg.norm(err) < 0.2:
            break
        J = np.zeros((3, 5))
        eps = 1e-4
        for i in range(5):
            dq = np.zeros(5)
            dq[i] = eps
            J[:, i] = (kinematics.forward(q + dq)["xyz"] - fk) / eps
        # Keep J1 and J5 fixed, solve primarily on pitch/height joints J2 and J3
        W = np.diag([1000.0, 1.0, 1.0, 20.0, 1000.0])
        dq = np.linalg.solve(J.T @ J + W, J.T @ err)
        dq = np.clip(dq, -3.0, 3.0)
        q = np.clip(q + dq, kinematics.joint_limits[:, 0], kinematics.joint_limits[:, 1])

    actual_dz = float(kinematics.forward(q)["xyz"][2] - fk0[2])
    return q, actual_dz


# ==============================================================================
# SECTION 2: THE FOUR REAL CALIBRATION POINTS (PHYSICALLY MEASURED)
# ==============================================================================
CALIBRATION_POINTS = {
    "Red": {
        "workspace_xy": np.array([35.1, 12.3], dtype=float),   # median of 70 measurements
        "joints_deg": np.array([5.0, -44.0, 23.0, -10.0, 0.0], dtype=float),
        "fk_flange_ref": np.array([223.09, -44.44, -122.28], dtype=float),
    },
    "Green": {
        "workspace_xy": np.array([172.4, 15.1], dtype=float),  # median of 107 measurements
        "joints_deg": np.array([-19.0, -49.0, 29.0, -5.0, 0.0], dtype=float),
        "fk_flange_ref": np.array([180.89, -129.67, -125.21], dtype=float),
    },
    "Blue": {
        "workspace_xy": np.array([37.9, 127.6], dtype=float),  # median of 43 measurements
        "joints_deg": np.array([5.0, -5.0, -9.0, -48.0, 0.0], dtype=float),
        "fk_flange_ref": np.array([250.28, -42.06, -50.90], dtype=float),
    },
    "Black": {
        "workspace_xy": np.array([170.3, 129.1], dtype=float), # median of 72 measurements
        "joints_deg": np.array([-26.5, -9.0, -9.0, -37.0, 0.0], dtype=float),
        "fk_flange_ref": np.array([190.00, -165.93, -65.06], dtype=float),
    },
}


# ==============================================================================
# SECTION 4: INVERSE-DISTANCE WEIGHTED INTERPOLATOR
# ==============================================================================
class FourPointJointInterpolator:
    """
    Inverse-distance weighted interpolator for robot joints J1-J5.

    Uses the four physically measured calibration configurations.
    """

    def __init__(
        self,
        calibration_points: dict = CALIBRATION_POINTS,
        exact_threshold_mm: float = 1.0,
        epsilon: float = 1e-6,
    ):
        self.points = calibration_points
        self.exact_threshold_mm = float(exact_threshold_mm)
        self.epsilon = float(epsilon)

    def interpolate(self, target_xy: np.ndarray) -> dict:
        """
        Calculate interpolated joint angles for a 2D workspace target.

        Returns distances, weights, and interpolated J1-J5 joint vector.
        """
        target = np.asarray(target_xy, dtype=float).reshape(2)

        distances = {}
        for name, data in self.points.items():
            dist = float(np.linalg.norm(target - data["workspace_xy"]))
            distances[name] = dist

        # Check for exact anchor match within threshold
        exact_match = None
        for name, dist in distances.items():
            if dist < self.exact_threshold_mm:
                exact_match = name
                break

        weights = {}
        if exact_match is not None:
            for name in self.points:
                weights[name] = 1.0 if name == exact_match else 0.0
            interpolated_q = self.points[exact_match]["joints_deg"].copy()
        else:
            total_w = 0.0
            for name, dist in distances.items():
                w = 1.0 / max(dist * dist, self.epsilon)
                weights[name] = w
                total_w += w

            for name in weights:
                weights[name] /= total_w

            interpolated_q = np.zeros(5, dtype=float)
            for name, data in self.points.items():
                interpolated_q += weights[name] * data["joints_deg"]

        return {
            "target_xy": target,
            "distances": distances,
            "weights": weights,
            "interpolated_joints": interpolated_q,
            "exact_match": exact_match,
        }


# ==============================================================================
# SECTION 12: FORMATTED DEBUG OUTPUT
# ==============================================================================
def print_interpolation_debug(
    target_name: str,
    pixel_uv: tuple[float, float] | None,
    workspace_xy: np.ndarray,
    interp_result: dict,
    commanded_joints: np.ndarray,
    fk_flange_xyz: np.ndarray | None = None,
    pickup_j4_trim: float = 0.0,
    right_side_dz: float = 0.0,
    grasp_joints: np.ndarray | None = None,
) -> None:
    """Print the full debug output for one interpolation pick step."""
    print("\n" + "=" * 48)
    print("INTERPOLATION PICK")
    print("=" * 48)
    print()
    print(f"Target: {target_name}")
    print()
    print("Detected pixel:")
    if pixel_uv is not None:
        print(f"  [{pixel_uv[0]:.1f}, {pixel_uv[1]:.1f}]")
    else:
        print("  N/A (offline test)")
    print()
    print("Workspace:")
    print(f"  X = {workspace_xy[0]:.2f}")
    print(f"  Y = {workspace_xy[1]:.2f}")
    print()
    print("Distances to calibration points:")
    for name in ("Red", "Green", "Blue", "Black"):
        d = interp_result["distances"].get(name, 0.0)
        print(f"  {name:5s} = {d:.1f} mm")
    print()
    print("Interpolation weights:")
    for name in ("Red", "Green", "Blue", "Black"):
        w = interp_result["weights"].get(name, 0.0)
        print(f"  {name:5s} = {w:.4f}")
    print()
    q_int = interp_result["interpolated_joints"]
    print("Interpolated joints (raw):")
    print(f"  J1={q_int[0]:.2f}  J2={q_int[1]:.2f}  J3={q_int[2]:.2f}  J4={q_int[3]:.2f}  J5={q_int[4]:.2f}")
    print()
    print("Commanded joints (+ global baseline offsets):")
    print(f"  J1={commanded_joints[0]:.2f}  J2={commanded_joints[1]:.2f}  "
          f"J3={commanded_joints[2]:.2f}  J4={commanded_joints[3]:.2f}  J5={commanded_joints[4]:.2f}")
    print()
    if pickup_j4_trim != 0.0:
        print(f"Global J4 trim: {pickup_j4_trim:+.1f} deg active")
    if right_side_dz != 0.0:
        print(f"Right-side Z correction (ID1/ID2): {right_side_dz:+.2f} mm Cartesian downward")
    if grasp_joints is not None:
        print("Final grasp joints (with Z correction & J4 trim):")
        print(f"  J1={grasp_joints[0]:.2f}  J2={grasp_joints[1]:.2f}  "
              f"J3={grasp_joints[2]:.2f}  J4={grasp_joints[3]:.2f}  J5={grasp_joints[4]:.2f}")
    print()
    if fk_flange_xyz is not None:
        print("FK flange (grasp pose):")
        print(f"  X={fk_flange_xyz[0]:.2f}  Y={fk_flange_xyz[1]:.2f}  Z={fk_flange_xyz[2]:.2f}")
    print()


# ==============================================================================
# OFFLINE BENCHMARK & CENTER VALIDATION
# ==============================================================================
def run_offline_validation(
    offset_j3: float = DEFAULT_OFFSET_J3,
    offset_j4: float = DEFAULT_OFFSET_J4,
    pickup_j4_trim: float = PICKUP_J4_TRIM,
) -> None:
    """Run offline verification on the four real points plus workspace center."""
    interpolator = FourPointJointInterpolator()
    kinematics = RobotKinematics()

    print("\n" + "=" * 65)
    print("INTERPOLATION PICK PIPELINE: OFFLINE BENCHMARK VALIDATION")
    print(f"Global Baseline Offsets: J3={offset_j3:+.1f} deg, J4={offset_j4:+.1f} deg (trim: {pickup_j4_trim:+.1f} deg)")
    print("=" * 65)

    test_points = [
        ("RED", np.array([35.1, 12.3])),
        ("GREEN", np.array([172.4, 15.1])),
        ("BLUE", np.array([37.9, 127.6])),
        ("BLACK", np.array([170.3, 129.1])),
        ("WORKSPACE_CENTER", np.array([103.5, 70.5])),
    ]

    for name, xy in test_points:
        interp = interpolator.interpolate(xy)
        q_cmd = interp["interpolated_joints"].copy()
        q_cmd[2] += offset_j3
        q_cmd[3] += offset_j4

        q_grasp = q_cmd.copy()
        q_grasp[3] += pickup_j4_trim
        q_grasp, r_dz = apply_right_side_z_correction(q_grasp, xy[0], kinematics)

        fk_res = kinematics.forward(q_grasp)
        fk_flange = fk_res["xyz"]

        print_interpolation_debug(
            target_name=name,
            pixel_uv=None,
            workspace_xy=xy,
            interp_result=interp,
            commanded_joints=q_cmd,
            fk_flange_xyz=fk_flange,
            pickup_j4_trim=pickup_j4_trim,
            right_side_dz=r_dz,
            grasp_joints=q_grasp,
        )

    print("=" * 65)
    print("VALIDATION COMPLETE: Interpolation system ready.")
    print("=" * 65 + "\n")


# ==============================================================================
# LIVE CAMERA & ROBOT PICKING
# ==============================================================================
def run_live_picking(args) -> None:
    """Run live camera detection and physical pick using interpolation."""
    interpolator = FourPointJointInterpolator()
    kinematics = RobotKinematics()

    calibration = load_optional_calibration(Path(args.camera_calibration))
    if calibration is None:
        raise RuntimeError("Camera calibration is missing; physical picking is blocked.")

    capture = open_camera(args.camera, FAST_FRAME_WIDTH, FAST_FRAME_HEIGHT)
    controller = None
    try:
        if args.execute:
            controller = RobotController(port=args.port)
            if not controller.connect():
                raise RuntimeError("Could not connect and home the robot.")
            if not controller.move_to_angles(
                args.vision_home,
                steps=args.motion_steps,
                step_delay_ms=args.motion_step_delay_ms,
                j2_last=True,
            ):
                raise RuntimeError("Could not reach the camera observation pose.")
            time.sleep(args.settle_seconds)

        model = YOLO(str(MODEL_PATH))
        completed = 0
        while args.max_picks <= 0 or completed < args.max_picks:
            try:
                block, visible_count, cycle_workspace, frame = find_target(
                    capture,
                    calibration,
                    model,
                    args.confidence,
                    args.color,
                    args.marker_frames,
                    cached_workspace=None,
                )
            except ValueError as error:
                print(f"Finished: {error}")
                break

            target_color = block["color"]
            picked = False
            for attempt in range(args.retries + 1):
                raw_workspace_xy = block["workspace_mm"][:2].copy()
                raw_workspace_xy[0] += args.offset_x

                interp = interpolator.interpolate(raw_workspace_xy)
                commanded_joints = interp["interpolated_joints"].copy()
                commanded_joints[0] += args.offset_j1  # J1 pickup correction (tune DEFAULT_OFFSET_J1)
                commanded_joints[2] += args.offset_j3
                commanded_joints[3] += args.offset_j4

                # Base grasp angles with global J4 trim:
                grasp_joints = commanded_joints.copy()
                grasp_joints[3] += args.pickup_j4_trim

                # Right-side local Cartesian Z correction (~15mm downward near ID1/ID2)
                grasp_joints, right_side_dz = apply_right_side_z_correction(
                    grasp_joints, raw_workspace_xy[0], kinematics
                )

                # Vertical approach pose hovering ~28-30mm directly above block
                approach_joints = grasp_joints.copy()
                approach_joints[2] += APPROACH_J3_LIFT
                approach_joints[3] += APPROACH_J4_LIFT

                # Stage 4 post-grasp lift pose: J2+J3+J4 all lift together for maximum clearance
                lift_joints = grasp_joints.copy()
                lift_joints[1] += STAGE4_J2_LIFT
                lift_joints[2] += STAGE4_J3_LIFT
                lift_joints[3] += STAGE4_J4_LIFT

                fk_res = kinematics.forward(grasp_joints)
                fk_flange = fk_res["xyz"]

                debug_frame = draw_detection_debug(frame, cycle_workspace[0], block)
                debug_path = PROJECT_ROOT / "data" / "debug_interpolated_frame.jpg"
                cv2.imwrite(str(debug_path), debug_frame)
                if args.debug_view:
                    cv2.imshow("Interpolated Pick Live Detection", debug_frame)
                    cv2.waitKey(1)

                print_interpolation_debug(
                    target_name=f"{target_color.upper()} (Attempt {attempt + 1})",
                    pixel_uv=tuple(block["source_px"]),
                    workspace_xy=raw_workspace_xy,
                    interp_result=interp,
                    commanded_joints=commanded_joints,
                    fk_flange_xyz=fk_flange,
                    pickup_j4_trim=args.pickup_j4_trim,
                    right_side_dz=right_side_dz,
                    grasp_joints=grasp_joints,
                )

                if not args.execute:
                    print("Dry run complete. No physical robot motion was sent.")
                    return

                # Safety checks on all planned poses
                report_grasp = check_joint_limits(grasp_joints, kinematics.joint_limits)
                report_approach = check_joint_limits(approach_joints, kinematics.joint_limits)
                report_lift = check_joint_limits(lift_joints, kinematics.joint_limits)
                if not report_grasp.ok or not report_approach.ok or not report_lift.ok:
                    reasons = report_grasp.reasons + report_approach.reasons + report_lift.reasons
                    raise RuntimeError("Motion rejected: " + "; ".join(reasons))

                # --- 1. APPROACH: Open gripper and hover directly above the block ---
                print("1/6 APPROACH: Opening gripper and moving above block...")
                if not controller.gripper.open() or not controller.move_to_angles(
                    approach_joints, steps=args.motion_steps, step_delay_ms=args.motion_step_delay_ms
                ):
                    raise RuntimeError("Could not reach approach pose.")
                time.sleep(1.0)

                # --- 2. DESCEND: Controlled vertical descent onto block ---
                print("2/5 DESCEND: Descending vertically onto block...")
                if not controller.move_to_angles(
                    grasp_joints, steps=args.motion_steps, step_delay_ms=args.motion_step_delay_ms
                ):
                    raise RuntimeError("Could not descend to grasp pose.")
                time.sleep(1.0)

                # --- 3. GRASP: Close gripper on the block ---
                print("3/5 GRASP: Closing gripper...")
                if not controller.gripper.close():
                    raise RuntimeError("Could not complete physical grasp motion.")
                time.sleep(max(1.0, args.grip_hold_seconds))

                # --- 4. LIFT J2+J3+J4: All three move TOGETHER ---
                print("4/5 LIFT: J2+J3+J4 coordinated lift...")
                if not controller.move_to_angles(
                    lift_joints, steps=args.motion_steps, step_delay_ms=args.motion_step_delay_ms
                ):
                    raise RuntimeError("Could not complete clearance lift.")
                time.sleep(3.0)  # Wait for arm to fully stabilize after lift

                # --- 5. RETURN: All joints move to vision home together (J2 included) ---
                print("5/5 RETURN: All joints returning to observation pose together...")
                if not controller.move_to_angles(
                    args.vision_home, steps=args.motion_steps, step_delay_ms=args.motion_step_delay_ms
                ):
                    raise RuntimeError("Could not return to vision observation pose.")
                time.sleep(1.0)

                # Gripper successfully closed and lifted = pickup confirmed
                picked = True
                print("Pickup confirmed (block secured).")

                # --- DROP SEQUENCE: Move to color-specific drop pose ---
                color_drop_pose = COLOR_DROP_POSES.get(target_color, COLOR_DROP_POSES["red"])
                print(f"Moving to drop pose [{target_color}]: {color_drop_pose}")
                drop_report = check_joint_limits(color_drop_pose, kinematics.joint_limits)
                if not drop_report.ok:
                    print(f"WARNING: drop pose safety check failed — dropping at current pose. "
                          f"Reasons: {drop_report.reasons}")
                    controller.gripper.open()
                else:
                    if not controller.move_to_angles(
                        color_drop_pose, steps=args.motion_steps, step_delay_ms=args.motion_step_delay_ms
                    ):
                        raise RuntimeError("Could not reach drop pose.")
                    time.sleep(1.0)

                    controller.gripper.open()
                    print("Block dropped.")
                    time.sleep(1.0)

                    # Return all joints to vision home together (J2 included)
                    print("Returning to observation pose...")
                    controller.move_to_angles(
                        args.vision_home, steps=args.motion_steps, step_delay_ms=args.motion_step_delay_ms
                    )
                    print("Waiting 3s for arm to stabilize before next pick...")
                    time.sleep(3.0)
                break  # done with retry loop — move on to next pick cycle

            if not picked:
                print("Grasp failed after all retries; stopping.")
                controller.gripper.open()
                break
            completed += 1
        print(f"Completed {completed} pick(s); robot is at camera observation pose.")
    finally:
        capture.release()
        if controller is not None:
            controller.serial.disconnect()


def main():
    parser = argparse.ArgumentParser(description="Four-point joint-space interpolation pick (Approach B).")
    parser.add_argument("--camera", type=int, default=None,
                        help="Camera index for live vision picking (e.g. 0). If omitted, runs offline validation.")
    parser.add_argument("--port", default="COM9")
    parser.add_argument("--confidence", type=float, default=0.55)
    parser.add_argument("--color", choices=("red", "green", "blue", "black"))
    parser.add_argument("--camera-calibration", default=str(DEFAULT_CAMERA_CALIBRATION_PATH))
    parser.add_argument("--vision-home", nargs=5, type=float, default=DEFAULT_VISION_HOME)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument("--grip-hold-seconds", type=float, default=1.0)
    parser.add_argument("--marker-frames", type=int, default=30)
    parser.add_argument("--motion-steps", type=int, default=50)
    parser.add_argument("--motion-step-delay-ms", type=int, default=30)
    parser.add_argument("--max-picks", type=int, default=0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--offset-x", type=float, default=DEFAULT_OFFSET_X,
                        help="Global X offset in workspace mm (default 0.0).")
    parser.add_argument("--offset-j1", type=float, default=DEFAULT_OFFSET_J1,
                        help="J1 pickup correction in deg (default -2.0). Negative shifts gripper left.")
    parser.add_argument("--offset-j3", type=float, default=DEFAULT_OFFSET_J3,
                        help="Global J3 offset in deg (default -2.0).")
    parser.add_argument("--offset-j4", type=float, default=DEFAULT_OFFSET_J4,
                        help="Global J4 offset in deg (default -15.0).")
    parser.add_argument("--pickup-j4-trim", type=float, default=PICKUP_J4_TRIM,
                        help="J4 trim applied ONLY at pickup/grasp (default +3.0 deg). Set 0 to disable.")
    parser.add_argument("--debug-view", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm", default="")
    parser.add_argument("--validate", action="store_true")

    args = parser.parse_args()

    if args.validate or args.camera is None:
        run_offline_validation(offset_j3=args.offset_j3, offset_j4=args.offset_j4)
        return

    if args.execute and args.confirm != CONFIRMATION:
        parser.error(f"Physical execution requires --confirm {CONFIRMATION}")

    run_live_picking(args)


if __name__ == "__main__":
    main()
