"""Four-marker eye-in-hand pick pipeline. Isolated from existing pick scripts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from calibration.camera_calibration import CameraCalibration, DEFAULT_CAMERA_CALIBRATION_PATH
from industrial_eye_in_hand.aruco_workspace import detect_four_markers, workspace_quad_px
from industrial_eye_in_hand.coordinate_frames import (
    T_base_camera,
    orthonormal_basis_from_markers,
    project_base_point_to_image,
    workspace_to_base,
)
from industrial_eye_in_hand.inverse_kinematics import VerifiedInverseKinematics
from industrial_eye_in_hand.perspective_transform import compute_perspective, warp_workspace
from industrial_eye_in_hand.pixel_to_world import pixel_to_workspace_mm, verified_workspace_point
from industrial_eye_in_hand.robot_controller import IndustrialRobotController
from industrial_eye_in_hand.safety_checks import (
    check_ik_solution,
    check_joint_limits,
    check_self_collision,
    check_workspace_box,
    merge,
)
from robot.hand_eye import HandEyeCalibration
from vision.block_detector import MODEL_PATH, classify_color
from vision.camera_config import (
    DEFAULT_CAMERA_FOURCC,
    DEFAULT_CAMERA_FPS,
    DEFAULT_CAMERA_INDEX,
    FAST_FRAME_HEIGHT,
    FAST_FRAME_WIDTH,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Industrial workflow is isolated from the legacy single-marker calibration.
DEFAULT_HAND_EYE_PATH = PROJECT_ROOT / "data" / "calibration" / "industrial_eye_in_hand_hand_eye.json"
EXECUTION_CONFIRMATION = "INDUSTRIAL_ARUCO_PICK"
DEFAULT_VISION_HOME = (0.0, 20.0, 22.0, -100.0, 0.0)


def load_optional_calibration(path: Path) -> CameraCalibration | None:
    if not path.is_file():
        return None
    return CameraCalibration.load(path)


def hand_eye_is_motion_approved(path: Path) -> bool:
    """Require a separate real-arm validation before this calibration can move."""
    if not path.is_file():
        return False
    return bool(json.loads(path.read_text(encoding="utf-8")).get("approved_for_motion", False))


def approximate_intrinsics(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    fx = fy = 0.9 * float(width)
    camera_matrix = np.array(
        [[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.zeros((1, 5), dtype=np.float64)
    return camera_matrix, dist


def open_camera(index: int, width: int, height: int):
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*DEFAULT_CAMERA_FOURCC))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, DEFAULT_CAMERA_FPS)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {index}.")
    return capture


def read_fresh_frame(capture, calibration: CameraCalibration | None):
    for _ in range(5):
        capture.grab()
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError("Camera frame read failed.")
    if calibration is not None:
        frame = calibration.undistort(frame)
    return frame


def detect_blocks_in_rectified(rectified, model, confidence: float, excluded_mask=None):
    """Return every colored block found inside the marker workspace."""
    hsv = cv2.cvtColor(rectified, cv2.COLOR_BGR2HSV)
    blocks = []
    for result in model.predict(rectified, conf=confidence, verbose=False):
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            color = classify_color(hsv, x1, y1, x2, y2)
            if color is None:
                continue
            candidate = {
                "color": color,
                "confidence": float(box.conf[0]),
                "pixel_xy": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            }
            if excluded_mask is not None:
                center_x, center_y = (round(value) for value in candidate["pixel_xy"])
                center_x = int(np.clip(center_x, 0, excluded_mask.shape[1] - 1))
                center_y = int(np.clip(center_y, 0, excluded_mask.shape[0] - 1))
                if excluded_mask[center_y, center_x] != 0:
                    continue
            blocks.append(candidate)
    return sorted(blocks, key=lambda item: item["confidence"], reverse=True)


def detect_block_in_rectified(rectified, model, confidence: float, excluded_mask=None):
    """Keep the execution path intentionally limited to the best one block."""
    blocks = detect_blocks_in_rectified(rectified, model, confidence, excluded_mask)
    return blocks[0] if blocks else None


def rectified_pixel_to_source(rectified_xy, warp_matrix):
    inverse = np.linalg.inv(warp_matrix)
    x, y = rectified_xy
    mapped = inverse @ np.array([x, y, 1.0], dtype=np.float64)
    return np.array([mapped[0] / mapped[2], mapped[1] / mapped[2]])


def marker_exclusion_mask(detection, warp_matrix, rectified_shape) -> np.ndarray:
    """Mask marker cards after rectification so they cannot become black blocks."""
    mask = np.zeros(rectified_shape[:2], dtype=np.uint8)
    for marker in detection.markers.values():
        corners = marker.corners_px.astype(np.float32).reshape(1, 4, 2)
        warped = cv2.perspectiveTransform(corners, warp_matrix)[0].astype(np.int32)
        cv2.fillPoly(mask, [warped], 255)
    # The printed card and quiet border extend beyond the black marker square.
    return cv2.dilate(mask, np.ones((21, 21), dtype=np.uint8))


def draw_debug(
    frame,
    detection,
    workspace_mm,
    base_xyz,
    projected,
    message: str,
    block=None,
    preview_blocks=(),
):
    overlay = frame.copy()
    quad = workspace_quad_px(detection).astype(int)
    cv2.polylines(overlay, [quad.reshape(-1, 1, 2)], True, (0, 255, 0), 2)
    for preview_block in preview_blocks:
        bx, by = np.round(preview_block["source_px"]).astype(int)
        cv2.circle(overlay, (bx, by), 5, (0, 0, 255), -1)
        cv2.putText(overlay, preview_block["color"], (bx + 7, by + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 1, cv2.LINE_AA)
    if block is not None:
        bx, by = np.round(block["source_px"]).astype(int)
        cv2.circle(overlay, (bx, by), 6, (0, 0, 255), -1)
        cv2.putText(
            overlay,
            f"{block['color']} {workspace_mm[0]:.1f},{workspace_mm[1]:.1f} mm",
            (bx + 8, by + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
    if projected is not None:
        px, py = np.round(projected).astype(int)
        cv2.drawMarker(overlay, (px, py), (255, 0, 0), cv2.MARKER_TILTED_CROSS, 16, 2)
        cv2.putText(
            overlay,
            f"base {base_xyz[0]:.1f},{base_xyz[1]:.1f},{base_xyz[2]:.1f} mm",
            (px + 8, py - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 0),
            1,
        )
    cv2.putText(
        overlay,
        message[:90],
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0) if message.startswith("OK") else (0, 0, 255),
        2,
    )
    return overlay


def abort(overlay, window_name, reasons, wait_ms: int) -> None:
    print("STOPPED. No robot motion was sent.")
    for reason in reasons:
        print(f"  - {reason}")
    if overlay is not None:
        cv2.imshow(window_name, overlay)
        cv2.waitKey(wait_ms)


def draw_preview_problem(frame, message: str):
    """Keep the live camera visible while marker validation is failing."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 38), (20, 20, 20), -1)
    cv2.putText(overlay, message[:105], (12, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (0, 0, 255), 2, cv2.LINE_AA)
    return overlay


def run_live_preview(capture, calibration, model, confidence: float) -> None:
    """Continuously show markers and block detection without robot motion."""
    window = "industrial_eye_in_hand_preview"
    rectified_window = "industrial_eye_in_hand_rectified"
    last_status = None
    print("Live preview started. Press Q or Escape to close. No robot command will be sent.")
    while True:
        frame = read_fresh_frame(capture, calibration)
        height, width = frame.shape[:2]
        if calibration is None:
            camera_matrix, dist_coeffs = approximate_intrinsics(width, height)
        else:
            camera_matrix = calibration.camera_matrix
            dist_coeffs = calibration.distortion_coefficients
        try:
            detection = detect_four_markers(frame, camera_matrix, dist_coeffs)
            perspective = compute_perspective(detection)
            centres_camera = np.vstack([
                detection.markers[marker_id].tvec_mm for marker_id in (0, 1, 2, 3)
            ])
            camera_workspace = orthonormal_basis_from_markers(centres_camera)
            rectified, warp = warp_workspace(frame, detection, perspective)
            excluded_mask = marker_exclusion_mask(detection, warp, rectified.shape)
            blocks = detect_blocks_in_rectified(rectified, model, confidence, excluded_mask)
            if not blocks:
                status = "Markers found. Put one colored block inside the green workspace outline."
                overlay = draw_debug(frame, detection, np.zeros(3), np.zeros(3), None, status)
            else:
                preview_blocks = []
                for block in blocks:
                    source_px = rectified_pixel_to_source(block["pixel_xy"], warp)
                    block["source_px"] = source_px
                    # Four-marker homography is the table-plane authority.
                    # The optional camera-ray estimate can disagree when its
                    # hand-eye/intrinsics model is imperfect, but must not hide
                    # valid blocks in the marker-derived preview.
                    workspace_mm = pixel_to_workspace_mm(source_px, perspective)
                    preview_blocks.append({**block, "workspace_mm": workspace_mm})
                lead = preview_blocks[0]
                status = f"OK {len(preview_blocks)} block(s); best: {lead['color']} at {lead['workspace_mm'][0]:.1f},{lead['workspace_mm'][1]:.1f} mm"
                overlay = draw_debug(
                    frame, detection, lead["workspace_mm"], np.zeros(3), None, status,
                    preview_blocks=preview_blocks,
                )
            cv2.imshow(rectified_window, rectified)
        except ValueError as error:
            status = str(error)
            overlay = draw_preview_problem(frame, status)
        if status != last_status:
            print(status)
            last_status = status
        cv2.imshow(window, overlay)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Four-marker industrial eye-in-hand pick (isolated package)."
    )
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX)
    parser.add_argument("--camera-calibration", default=str(DEFAULT_CAMERA_CALIBRATION_PATH))
    parser.add_argument("--hand-eye", default=str(DEFAULT_HAND_EYE_PATH))
    parser.add_argument("--port", default="COM9")
    parser.add_argument("--confidence", type=float, default=0.55)
    parser.add_argument("--grasp-height-mm", type=float, default=7.5)
    parser.add_argument("--approach-height-mm", type=float, default=40.0)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument(
        "--vision-home",
        nargs=5,
        type=float,
        default=DEFAULT_VISION_HOME,
        metavar=("J1", "J2", "J3", "J4", "J5"),
        help="Camera-down pose above the four markers. Default is the proven observation pose.",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm", default="")
    args = parser.parse_args()
    if args.execute and args.confirm != EXECUTION_CONFIRMATION:
        parser.error(f"Physical motion requires --confirm {EXECUTION_CONFIRMATION}")

    window = "industrial_eye_in_hand"
    calibration = load_optional_calibration(Path(args.camera_calibration))
    hand_eye_path = Path(args.hand_eye)
    hand_eye = HandEyeCalibration.load(hand_eye_path) if hand_eye_path.is_file() else None
    hand_eye_approved = hand_eye_is_motion_approved(hand_eye_path)
    ik = VerifiedInverseKinematics()
    model = YOLO(str(MODEL_PATH))
    capture = open_camera(args.camera, FAST_FRAME_WIDTH, FAST_FRAME_HEIGHT)
    controller = None
    overlay = None
    try:
        if calibration is None:
            print(
                "WARNING: camera_calibration.npz missing. Using approximate intrinsics. "
                "--execute is blocked until lens calibration exists."
            )
        if hand_eye is None:
            print(
                f"WARNING: hand-eye file missing ({hand_eye_path}). "
                "Base-frame targets cannot be trusted. --execute is blocked."
            )
        if not hand_eye_approved:
            print("Industrial hand-eye candidate is preview-only until physically validated.")
        if args.execute and (calibration is None or hand_eye is None or not hand_eye_approved):
            abort(
                None,
                window,
                ["Refusing execute without a camera calibration and motion-approved industrial hand-eye file."],
                1,
            )
            return

        if not args.execute:
            run_live_preview(capture, calibration, model, args.confidence)
            return

        vision_home = np.asarray(args.vision_home, dtype=float)
        if args.execute:
            controller = IndustrialRobotController(port=args.port)
            if not controller.connect():
                raise RuntimeError("Could not connect and home the robot.")
            if not controller.move_to_angles_safe(vision_home, ik.kinematics):
                abort(None, window, ["Could not reach the vision-home pose safely."], 1)
                return
            time.sleep(args.settle_seconds)

        frame = read_fresh_frame(capture, calibration)
        height, width = frame.shape[:2]
        if calibration is not None:
            camera_matrix = calibration.camera_matrix
            dist_coeffs = calibration.distortion_coefficients
        else:
            camera_matrix, dist_coeffs = approximate_intrinsics(width, height)

        try:
            detection = detect_four_markers(frame, camera_matrix, dist_coeffs)
            perspective = compute_perspective(detection)
        except ValueError as error:
            overlay = frame.copy()
            cv2.putText(
                overlay,
                str(error)[:90],
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )
            abort(overlay, window, [str(error)], 0)
            cv2.waitKey(0)
            return

        centres_camera = np.vstack(
            [detection.markers[marker_id].tvec_mm for marker_id in (0, 1, 2, 3)]
        )
        T_cam_ws = orthonormal_basis_from_markers(centres_camera)
        rectified, warp = warp_workspace(frame, detection, perspective)
        excluded_mask = marker_exclusion_mask(detection, warp, rectified.shape)
        block_rectified = detect_block_in_rectified(
            rectified, model, args.confidence, excluded_mask
        )
        if block_rectified is None:
            overlay = draw_debug(
                frame, detection, np.zeros(3), np.zeros(3), None, "No block in workspace"
            )
            cv2.imshow("rectified_workspace", rectified)
            abort(overlay, window, ["YOLO found no colored block inside the rectified workspace."], 0)
            cv2.waitKey(0)
            return

        source_px = rectified_pixel_to_source(block_rectified["pixel_xy"], warp)
        block_rectified["source_px"] = source_px
        workspace_mm, _ray, disagree = verified_workspace_point(
            source_px, perspective, camera_matrix, T_cam_ws
        )
        grasp_workspace = workspace_mm.copy()
        grasp_workspace[2] = args.grasp_height_mm
        approach_workspace = workspace_mm.copy()
        approach_workspace[2] = args.grasp_height_mm + args.approach_height_mm

        if hand_eye is None:
            overlay = draw_debug(
                frame,
                detection,
                workspace_mm,
                np.zeros(3),
                None,
                "OK markers+box; hand-eye missing so no base XYZ",
                block_rectified,
            )
            cv2.imshow("rectified_workspace", rectified)
            abort(
                overlay,
                window,
                [
                    "Four markers and a block were found, but hand-eye is missing so "
                    "the robot was not commanded."
                ],
                0,
            )
            cv2.waitKey(0)
            return

        home_angles = vision_home if args.execute else vision_home
        T_bg = ik.forward(home_angles)["T"]
        T_bc = T_base_camera(T_bg, hand_eye)
        grasp_base = workspace_to_base(T_bc, T_cam_ws, grasp_workspace)
        approach_base = workspace_to_base(T_bc, T_cam_ws, approach_workspace)
        projected = project_base_point_to_image(
            grasp_base, T_bc, camera_matrix, dist_coeffs
        )

        ws_check_grasp = ik.workspace_check(grasp_base)
        ws_check_approach = ik.workspace_check(approach_base)
        safety = merge(
            check_workspace_box(grasp_base, workspace_mm, perspective.destination_mm),
            check_workspace_box(approach_base, workspace_mm, perspective.destination_mm),
        )
        if not ws_check_grasp["reachable"]:
            safety.fail("Grasp XYZ is outside the kinematic reach estimate.")
        if not ws_check_approach["reachable"]:
            safety.fail("Approach XYZ is outside the kinematic reach estimate.")

        approach_ik = ik.solve(approach_base, initial_guess_deg=home_angles)
        grasp_ik = ik.solve(grasp_base, initial_guess_deg=approach_ik.get("angles_deg"))
        safety = merge(
            safety,
            check_ik_solution(approach_ik, approach_base),
            check_ik_solution(grasp_ik, grasp_base),
        )
        if approach_ik.get("success"):
            safety = merge(
                safety,
                check_joint_limits(approach_ik["angles_deg"], ik.joint_limits),
                check_self_collision(ik.kinematics, approach_ik["angles_deg"]),
            )
        if grasp_ik.get("success"):
            safety = merge(
                safety,
                check_joint_limits(grasp_ik["angles_deg"], ik.joint_limits),
                check_self_collision(ik.kinematics, grasp_ik["angles_deg"]),
            )

        status = (
            f"OK  ws={workspace_mm[0]:.1f},{workspace_mm[1]:.1f}mm  "
            f"base={grasp_base[0]:.1f},{grasp_base[1]:.1f},{grasp_base[2]:.1f}mm  "
            f"rayΔ={disagree:.1f}mm"
        )
        if not safety.ok:
            status = "REJECT " + "; ".join(safety.reasons)[:70]
        overlay = draw_debug(
            frame, detection, workspace_mm, grasp_base, projected, status, block_rectified
        )
        cv2.imshow("rectified_workspace", rectified)
        cv2.imshow(window, overlay)
        print(status)
        print(
            f"Homography reproj={perspective.reprojection_error_px:.2f} px  "
            f"cond={perspective.condition_number:.2e}"
        )
        print(f"Block {block_rectified['color']}  workspace mm={np.round(workspace_mm, 2)}")
        print(f"Approach base mm={np.round(approach_base, 2)}")
        print(f"Grasp base mm={np.round(grasp_base, 2)}")

        if not safety.ok:
            abort(overlay, window, safety.reasons, 0)
            cv2.waitKey(0)
            return

        if not args.execute:
            print("Dry run complete. Overlay shows the validated target. Robot was not moved.")
            cv2.waitKey(0)
            return

        if not controller.gripper.open():
            abort(overlay, window, ["Could not open gripper."], 1)
            return
        if not controller.move_to_angles_safe(approach_ik["angles_deg"], ik.kinematics):
            abort(overlay, window, ["Approach move was rejected or failed."], 1)
            return
        time.sleep(0.4)
        if not controller.move_to_angles_safe(grasp_ik["angles_deg"], ik.kinematics):
            abort(overlay, window, ["Grasp descent was rejected or failed."], 1)
            return
        if not controller.gripper.close():
            abort(overlay, window, ["Could not close gripper."], 1)
            return
        time.sleep(0.4)
        if not controller.move_to_angles_safe(approach_ik["angles_deg"], ik.kinematics):
            abort(overlay, window, ["Lift move was rejected or failed."], 1)
            return
        if not controller.move_to_angles_safe(vision_home, ik.kinematics):
            abort(overlay, window, ["Return to vision-home was rejected or failed."], 1)
            return
        print("Industrial pick sequence completed; robot is at vision-home.")
        cv2.waitKey(500)
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if controller is not None:
            controller.disconnect()


if __name__ == "__main__":
    main()
