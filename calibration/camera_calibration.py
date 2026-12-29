"""Intrinsic USB-camera calibration using the printed 9 x 6 chessboard."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.camera_config import (
    DEFAULT_CAMERA_FOURCC,
    DEFAULT_CAMERA_FPS,
    DEFAULT_CAMERA_INDEX,
    FAST_FRAME_HEIGHT,
    FAST_FRAME_WIDTH,
    PROJECT_ROOT,
)


DEFAULT_CAMERA_CALIBRATION_PATH = (
    PROJECT_ROOT / "data" / "calibration" / "camera_calibration.npz"
)
DEFAULT_CHESSBOARD_INNER_CORNERS = (9, 6)
DEFAULT_SQUARE_SIZE_MM = 24.0
MINIMUM_CALIBRATION_VIEWS = 12
MAXIMUM_ACCEPTABLE_RMS_ERROR_PX = 0.8
DEFAULT_CAPTURE_DIAGNOSTICS_PATH = (
    PROJECT_ROOT / "data" / "calibration" / "camera_calibration_captures.npz"
)


@dataclass(frozen=True)
class CameraCalibration:
    """Camera intrinsics estimated from a real printed chessboard."""

    camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    image_size_px: tuple[int, int]
    rms_reprojection_error_px: float
    chessboard_inner_corners: tuple[int, int]
    square_size_mm: float

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            camera_matrix=self.camera_matrix,
            distortion_coefficients=self.distortion_coefficients,
            image_size_px=np.asarray(self.image_size_px, dtype=np.int32),
            rms_reprojection_error_px=np.asarray(self.rms_reprojection_error_px),
            chessboard_inner_corners=np.asarray(self.chessboard_inner_corners, dtype=np.int32),
            square_size_mm=np.asarray(self.square_size_mm),
        )

    @classmethod
    def load(cls, path: str | Path) -> "CameraCalibration":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Camera calibration is missing: {path}. Run calibration.camera_calibration first."
            )
        with np.load(path) as data:
            matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
            distortion = np.asarray(data["distortion_coefficients"], dtype=np.float64)
            image_size = tuple(int(value) for value in data["image_size_px"])
            corners = tuple(int(value) for value in data["chessboard_inner_corners"])
            return cls(
                camera_matrix=matrix,
                distortion_coefficients=distortion,
                image_size_px=image_size,
                rms_reprojection_error_px=float(data["rms_reprojection_error_px"]),
                chessboard_inner_corners=corners,
                square_size_mm=float(data["square_size_mm"]),
            )

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        """Remove radial and tangential lens distortion before any measurement."""
        frame_size = (int(frame.shape[1]), int(frame.shape[0]))
        if frame_size != self.image_size_px:
            raise ValueError(
                f"Frame is {frame_size}, but camera calibration is {self.image_size_px}. "
                "Use the same resolution for calibration and picking."
            )
        return cv2.undistort(frame, self.camera_matrix, self.distortion_coefficients)


def chessboard_object_points(inner_corners, square_size_mm: float) -> np.ndarray:
    """Return physical chessboard corner locations on its Z=0 plane in millimeters."""
    columns, rows = inner_corners
    points = np.zeros((columns * rows, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
    points *= float(square_size_mm)
    return points


def find_chessboard_corners(frame: np.ndarray, inner_corners=DEFAULT_CHESSBOARD_INNER_CORNERS):
    """Find and sub-pixel refine the printed board's inner corner intersections."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray,
        inner_corners,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        return None
    return cv2.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
    )


def _view_reprojection_errors(object_points, image_corners, rotations, translations,
                              camera_matrix, distortion_coefficients) -> np.ndarray:
    """Return one RMS pixel error for each captured chessboard view."""
    errors = []
    for corners, rotation, translation in zip(image_corners, rotations, translations):
        projected, _ = cv2.projectPoints(
            object_points, rotation, translation, camera_matrix,
            distortion_coefficients,
        )
        # OpenCV may return either (N, 1, 2) or (N, 2) corner arrays. Flatten
        # both first so each projected corner is compared only with its own
        # measured corner, never broadcast against the entire board.
        difference = projected.reshape(-1, 2) - np.asarray(corners).reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(difference ** 2, axis=1)))) )
    return np.asarray(errors, dtype=np.float64)


def calibrate_camera_robust(
    image_corners: list[np.ndarray], image_size_px: tuple[int, int],
    inner_corners=DEFAULT_CHESSBOARD_INNER_CORNERS,
    square_size_mm=DEFAULT_SQUARE_SIZE_MM,
    maximum_view_error_px: float = MAXIMUM_ACCEPTABLE_RMS_ERROR_PX,
):
    """Fit a lens model, iteratively excluding visibly inconsistent captures."""
    if len(image_corners) < MINIMUM_CALIBRATION_VIEWS:
        raise ValueError(
            f"At least {MINIMUM_CALIBRATION_VIEWS} successful chessboard captures are required."
        )
    object_points = chessboard_object_points(inner_corners, square_size_mm)
    kept_indices = list(range(len(image_corners)))
    # A bounded batch filter keeps a 100+ image session responsive. The old
    # one-at-a-time strategy could require more than one hundred full OpenCV
    # optimizations before reaching the good captures.
    for _ in range(8):
        if len(kept_indices) < MINIMUM_CALIBRATION_VIEWS:
            break
        kept_corners = [image_corners[index] for index in kept_indices]
        object_sets = [object_points.copy() for _ in kept_corners]
        rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
            object_sets, kept_corners, image_size_px, None, None
        )
        view_errors = _view_reprojection_errors(
            object_points, kept_corners, rotations, translations, matrix, distortion
        )
        if float(rms) <= maximum_view_error_px and float(np.max(view_errors)) <= maximum_view_error_px:
            calibration = CameraCalibration(
                camera_matrix=matrix,
                distortion_coefficients=distortion,
                image_size_px=tuple(map(int, image_size_px)),
                rms_reprojection_error_px=float(rms),
                chessboard_inner_corners=tuple(inner_corners),
                square_size_mm=float(square_size_mm),
            )
            return calibration, np.asarray(kept_indices, dtype=np.int32), view_errors
        median_error = float(np.median(view_errors))
        robust_threshold = max(
            maximum_view_error_px,
            median_error * 2.5,
        )
        rejected_positions = np.flatnonzero(view_errors > robust_threshold)
        if not len(rejected_positions):
            rejected_positions = np.array([int(np.argmax(view_errors))])
        # Limit a pass to the noisiest quarter of the remaining set. That
        # preserves enough viewpoints if the first fit was influenced by a
        # cluster of poor captures.
        maximum_batch = max(1, len(kept_indices) // 4)
        rejected_positions = rejected_positions[
            np.argsort(view_errors[rejected_positions])[-maximum_batch:]
        ]
        rejected_set = set(int(position) for position in rejected_positions)
        kept_indices = [
            index for position, index in enumerate(kept_indices)
            if position not in rejected_set
        ]
    raise ValueError(
        "Chessboard captures remain inconsistent after rejecting poor views. "
        "Take 20-30 sharp, well-lit views with the complete board visible."
    )


def calibrate_camera_from_corners(
    image_corners: list[np.ndarray], image_size_px: tuple[int, int],
    inner_corners=DEFAULT_CHESSBOARD_INNER_CORNERS, square_size_mm=DEFAULT_SQUARE_SIZE_MM,
) -> CameraCalibration:
    """Compatibility wrapper returning only the quality-checked lens calibration."""
    calibration, _, _ = calibrate_camera_robust(
        image_corners, image_size_px, inner_corners, square_size_mm
    )
    return calibration


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture chessboard views and calibrate the mounted USB camera.")
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX)
    parser.add_argument("--fast-camera", action="store_true", help="Use 640x360, the mounted camera's tested mode.")
    parser.add_argument("--output", default=str(DEFAULT_CAMERA_CALIBRATION_PATH))
    parser.add_argument("--captures-output", default=str(DEFAULT_CAPTURE_DIAGNOSTICS_PATH))
    parser.add_argument("--square-mm", type=float, default=DEFAULT_SQUARE_SIZE_MM)
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if args.fast_camera:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*DEFAULT_CAMERA_FOURCC))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, FAST_FRAME_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FAST_FRAME_HEIGHT)
        capture.set(cv2.CAP_PROP_FPS, DEFAULT_CAMERA_FPS)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    captures: list[np.ndarray] = []
    image_size = None
    print("Show the board at center, edges, near, far, and several tilts. SPACE captures; C calibrates; Q quits.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                continue
            image_size = (frame.shape[1], frame.shape[0])
            corners = find_chessboard_corners(frame)
            display = frame.copy()
            if corners is not None:
                cv2.drawChessboardCorners(display, DEFAULT_CHESSBOARD_INNER_CORNERS, corners, True)
            cv2.putText(display, f"captures: {len(captures)}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Camera calibration - SPACE capture, C calibrate, Q quit", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                if corners is None:
                    print("Chessboard not found; capture was not added.")
                else:
                    captures.append(corners)
                    print(f"Captured view {len(captures)}.")
            elif key == ord("c"):
                captures_path = Path(args.captures_output)
                captures_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    captures_path, image_corners=np.asarray(captures),
                    image_size_px=np.asarray(image_size),
                    inner_corners=np.asarray(DEFAULT_CHESSBOARD_INNER_CORNERS),
                    square_size_mm=np.asarray(args.square_mm),
                )
                try:
                    calibration, kept_indices, view_errors = calibrate_camera_robust(
                        captures, image_size, square_size_mm=args.square_mm
                    )
                except ValueError as error:
                    print(f"Calibration rejected: {error}")
                    print(f"Saved raw captures for diagnostics: {captures_path}")
                    continue
                calibration.save(args.output)
                rejected = len(captures) - len(kept_indices)
                print(
                    f"Saved {args.output}; RMS={calibration.rms_reprojection_error_px:.3f} px; "
                    f"kept={len(kept_indices)}/{len(captures)} views; "
                    f"worst-kept={float(np.max(view_errors)):.3f} px."
                )
                if rejected:
                    print(f"Rejected {rejected} inconsistent captures; raw captures saved to {captures_path}.")
                return
            elif key == ord("q"):
                return
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
