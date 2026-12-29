"""Pick with four ArUco markers and physically taught joint-space anchors."""

from __future__ import annotations
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from calibration.camera_calibration import DEFAULT_CAMERA_CALIBRATION_PATH
from industrial_eye_in_hand.aruco_workspace import detect_four_markers
from industrial_eye_in_hand.main import (
    DEFAULT_VISION_HOME,
    detect_blocks_in_rectified,
    load_optional_calibration,
    marker_exclusion_mask,
    open_camera,
    read_fresh_frame,
    rectified_pixel_to_source,
)
from industrial_eye_in_hand.pixel_to_world import pixel_to_workspace_mm
from industrial_eye_in_hand.perspective_transform import compute_perspective, warp_workspace
from industrial_eye_in_hand.safety_checks import check_joint_limits
from industrial_eye_in_hand.workspace_joint_map import WorkspaceJointMap
from robot.robot_controller import RobotController
from robot.robot_kinematics import RobotKinematics
from vision.block_detector import MODEL_PATH
from vision.camera_config import DEFAULT_CAMERA_INDEX, FAST_FRAME_HEIGHT, FAST_FRAME_WIDTH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAP_PATH = PROJECT_ROOT / "data" / "calibration" / "industrial_eye_in_hand_joint_map.json"
CONFIRMATION = "INDUSTRIAL_JOINT_PICK"
# Baseline physical correction from marker-workspace to gripper centre.
PICK_OFFSET_X = 0.0  # mm
PICK_OFFSET_J3 = -2.0  # deg
PICK_OFFSET_J4 = -15.0  # deg (original baseline offset)
POST_GRASP_J4_LIFT = 10.0  # deg


def draw_detection_debug(frame: np.ndarray, detection, block: dict | None) -> np.ndarray:
    """Draw the four ArUco markers, workspace boundary, and detected block on camera frame."""
    overlay = frame.copy()
    if detection is not None:
        for marker_id, marker in detection.markers.items():
            corners = np.round(marker.corners_px).astype(int)
            cv2.polylines(overlay, [corners], True, (0, 255, 255), 2)
            cx, cy = np.round(marker.center_px).astype(int)
            cv2.putText(
                overlay, f"ID{marker_id}", (cx - 10, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2, cv2.LINE_AA,
            )
        quad = np.vstack([detection.markers[m].center_px for m in (0, 1, 2, 3)]).astype(int)
        cv2.polylines(overlay, [quad.reshape(-1, 1, 2)], True, (0, 255, 0), 2)

    if block is not None and "source_px" in block:
        bx, by = np.round(block["source_px"]).astype(int)
        cv2.circle(overlay, (bx, by), 7, (0, 0, 255), -1)
        cv2.circle(overlay, (bx, by), 12, (255, 255, 255), 2)
        wxy = block.get("workspace_mm", [0, 0])
        label = f"{block.get('color', 'block')} [{wxy[0]:.1f}, {wxy[1]:.1f}] mm"
        cv2.putText(
            overlay, label, (bx + 12, by + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA,
        )
    return overlay


def find_target(
    capture, calibration, model, confidence: float, color: str | None,
    marker_frames: int, cached_workspace: tuple | None = None,
):
    """Wait for a valid four-marker frame, falling back to cached workspace within current cycle."""
    detection = None
    last_error = None
    frame = None
    for _ in range(marker_frames):
        frame = read_fresh_frame(capture, calibration)
        try:
            detection = detect_four_markers(
                frame, calibration.camera_matrix, calibration.distortion_coefficients
            )
            break
        except ValueError as error:
            last_error = error

    if detection is not None:
        perspective = compute_perspective(detection)
        active_workspace = (detection, perspective)
    elif cached_workspace is not None:
        detection, perspective = cached_workspace
        active_workspace = cached_workspace
        if frame is None:
            frame = read_fresh_frame(capture, calibration)
    else:
        raise ValueError(
            f"Could not acquire all four markers after {marker_frames} fresh frames: {last_error}"
        )

    rectified, warp = warp_workspace(frame, detection, perspective)
    blocks = detect_blocks_in_rectified(
        rectified, model, confidence, marker_exclusion_mask(detection, warp, rectified.shape)
    )
    converted = []
    for block in blocks:
        source_px = rectified_pixel_to_source(block["pixel_xy"], warp)
        workspace_mm = pixel_to_workspace_mm(source_px, perspective)
        converted.append({**block, "source_px": source_px, "workspace_mm": workspace_mm})
    if color:
        converted = [block for block in converted if block["color"] == color]
    if not converted:
        raise ValueError(f"No {color or 'colored'} block was found inside the marker workspace.")
    best_block = max(converted, key=lambda block: block["workspace_mm"][1])
    return best_block, len(converted), active_workspace, frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Four-marker direct joint-space pick.")
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX)
    parser.add_argument("--port", default="COM9")
    parser.add_argument("--confidence", type=float, default=0.55)
    parser.add_argument("--color", choices=("red", "green", "blue", "black"))
    parser.add_argument("--joint-map", default=str(DEFAULT_MAP_PATH))
    parser.add_argument("--camera-calibration", default=str(DEFAULT_CAMERA_CALIBRATION_PATH))
    parser.add_argument("--vision-home", nargs=5, type=float, default=DEFAULT_VISION_HOME)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument("--grip-hold-seconds", type=float, default=1.0,
                        help="Wait after closing the gripper before lifting.")
    parser.add_argument("--marker-frames", type=int, default=30,
                        help="Fresh frames to try while acquiring all four markers.")
    parser.add_argument("--motion-steps", type=int, default=50)
    parser.add_argument("--motion-step-delay-ms", type=int, default=30)
    parser.add_argument("--max-picks", type=int, default=0,
                        help="0 picks every currently visible block; positive limits the count.")
    parser.add_argument("--retries", type=int, default=2,
                        help="Extra attempts if the picked color remains visible.")
    parser.add_argument("--debug-view", action="store_true",
                        help="Display live OpenCV debug window with marker quad and block.")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm", default="")
    args = parser.parse_args()
    if args.execute and args.confirm != CONFIRMATION:
        parser.error(f"Physical motion requires --confirm {CONFIRMATION}")

    calibration = load_optional_calibration(Path(args.camera_calibration))
    if calibration is None:
        raise RuntimeError("Camera calibration is missing; physical picking is blocked.")
    joint_map = WorkspaceJointMap.load(args.joint_map)
    kinematics = RobotKinematics()
    capture = open_camera(args.camera, FAST_FRAME_WIDTH, FAST_FRAME_HEIGHT)
    controller = None
    try:
        if args.execute:
            controller = RobotController(port=args.port)
            if not controller.connect():
                raise RuntimeError("Could not connect and home the robot.")
            if not controller.move_to_angles(
                args.vision_home, steps=args.motion_steps,
                step_delay_ms=args.motion_step_delay_ms, j2_last=True,
            ):
                raise RuntimeError("Could not reach the camera observation pose.")
            time.sleep(args.settle_seconds)

        model = YOLO(str(MODEL_PATH))
        completed = 0
        while args.max_picks <= 0 or completed < args.max_picks:
            try:
                block, visible_count, cycle_workspace, frame = find_target(
                    capture, calibration, model, args.confidence, args.color,
                    args.marker_frames, cached_workspace=None,
                )
            except ValueError as error:
                print(f"Finished: {error}")
                break
            target_color = block["color"]
            picked = False
            for attempt in range(args.retries + 1):
                raw_workspace_xy = block["workspace_mm"][:2]
                commanded_workspace_xy = raw_workspace_xy + np.array([PICK_OFFSET_X, 0.0])
                grasp_angles = joint_map.grasp_angles(commanded_workspace_xy)
                grasp_angles[2] += PICK_OFFSET_J3
                grasp_angles[3] += PICK_OFFSET_J4
                j4_lift_angles = grasp_angles.copy()
                j4_lift_angles[3] += POST_GRASP_J4_LIFT

                # Draw four ArUco markers and detected block on camera frame
                debug_frame = draw_detection_debug(frame, cycle_workspace[0], block)
                debug_path = PROJECT_ROOT / "data" / "debug_detection_frame.jpg"
                cv2.imwrite(str(debug_path), debug_frame)
                if args.debug_view:
                    cv2.imshow("4-Block Baseline Detection", debug_frame)
                    cv2.waitKey(1)

                print("\n" + "=" * 65)
                print(f"[ORIGINAL 4-BLOCK BASELINE DEBUG] Target: {target_color.upper()} (Attempt {attempt + 1})")
                print(f"  Detected Block Pixel:   [{block['source_px'][0]:.1f}, {block['source_px'][1]:.1f}] px")
                print(f"  Raw Workspace X/Y:      [{raw_workspace_xy[0]:.1f}, {raw_workspace_xy[1]:.1f}] mm")
                print(f"  Final X/Y Sent to IK:   [{commanded_workspace_xy[0]:.1f}, {commanded_workspace_xy[1]:.1f}] mm")
                print(f"  Final IK Joint Angles:  [{grasp_angles[0]:.2f}, {grasp_angles[1]:.2f}, {grasp_angles[2]:.2f}, {grasp_angles[3]:.2f}, {grasp_angles[4]:.2f}] deg")
                print(f"  Debug Image Saved:      {debug_path}")
                print("=" * 65)
                report = check_joint_limits(grasp_angles, kinematics.joint_limits)
                lift_report = check_joint_limits(j4_lift_angles, kinematics.joint_limits)
                if not report.ok or not lift_report.ok:
                    raise RuntimeError("Motion rejected: " + "; ".join(report.reasons + lift_report.reasons))
                if not args.execute:
                    print("Dry run complete. No robot command was sent.")
                    return
                if not controller.gripper.open() or not controller.move_to_angles(
                    grasp_angles, steps=args.motion_steps, step_delay_ms=args.motion_step_delay_ms,
                ) or not controller.gripper.close():
                    raise RuntimeError("Could not complete the grasp motion.")
                time.sleep(args.grip_hold_seconds)
                if not controller.move_to_angles(
                    j4_lift_angles, steps=args.motion_steps, step_delay_ms=args.motion_step_delay_ms,
                ) or not controller.move_to_angles(
                    args.vision_home, steps=args.motion_steps,
                    step_delay_ms=args.motion_step_delay_ms, j2_last=True,
                ):
                    raise RuntimeError("Could not lift or return to the camera pose.")
                time.sleep(args.settle_seconds)
                try:
                    block, _, cycle_workspace, frame = find_target(
                        capture, calibration, model, args.confidence, target_color,
                        args.marker_frames, cached_workspace=cycle_workspace,
                    )
                    print(f"Verification: {target_color} still visible; retrying.")
                except ValueError:
                    picked = True
                    print("Verification passed.")
                controller.gripper.open()
                if picked:
                    break
            if not picked:
                print("Verification failed; stopping before the next block.")
                break
            completed += 1
        print(f"Completed {completed} pick(s); robot is at camera observation pose.")
    finally:
        capture.release()
        if controller is not None:
            controller.serial.disconnect()


if __name__ == "__main__":
    main()
