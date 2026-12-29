"""Perspective / homography from four marker centres to a millimetre plane."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from industrial_eye_in_hand.aruco_workspace import WorkspaceDetection

MAX_HOMOGRAPHY_REPROJ_PX = 2.5
MIN_WARP_WIDTH_PX = 200
MIN_WARP_HEIGHT_PX = 150


@dataclass(frozen=True)
class PerspectiveModel:
    H_pixel_to_mm: np.ndarray
    H_mm_to_pixel: np.ndarray
    destination_mm: np.ndarray
    warp_size_px: tuple[int, int]
    reprojection_error_px: float
    condition_number: float


def _destination_mm_from_markers(detection: WorkspaceDetection) -> np.ndarray:
    """Build a planar mm rectangle from 3-D marker centres projected onto their mean plane."""
    centres = np.vstack(
        [detection.markers[marker_id].tvec_mm for marker_id in (0, 1, 2, 3)]
    )
    origin = centres[0]
    x_axis = centres[1] - centres[0]
    x_len = np.linalg.norm(x_axis)
    if x_len < 20.0:
        raise ValueError("Markers 0 and 1 are too close to define the workspace X axis.")
    x_hat = x_axis / x_len
    y_raw = centres[3] - centres[0]
    z_hat = np.cross(x_hat, y_raw)
    z_norm = np.linalg.norm(z_hat)
    if z_norm < 1e-6:
        raise ValueError("Markers 0,1,3 are colinear; cannot define the table plane.")
    z_hat = z_hat / z_norm
    y_hat = np.cross(z_hat, x_hat)
    y_hat = y_hat / np.linalg.norm(y_hat)

    planar = []
    for point in centres:
        delta = point - origin
        planar.append([float(delta @ x_hat), float(delta @ y_hat)])
    planar = np.asarray(planar, dtype=np.float64)
    # Force a rectangle using measured width (0->1) and height (0->3).
    width = float(np.linalg.norm(planar[1] - planar[0]))
    height = float(np.linalg.norm(planar[3] - planar[0]))
    if width < 40.0 or height < 40.0:
        raise ValueError(
            f"Workspace rectangle is too small ({width:.1f} x {height:.1f} mm)."
        )
    return np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float64,
    )


def compute_perspective(detection: WorkspaceDetection) -> PerspectiveModel:
    source = detection.ordered_centers_px.astype(np.float32)
    destination = _destination_mm_from_markers(detection).astype(np.float32)
    homography, mask = cv2.findHomography(source, destination, method=0)
    if homography is None:
        raise ValueError("Homography estimation failed.")
    projected = cv2.perspectiveTransform(source.reshape(1, 4, 2), homography).reshape(4, 2)
    reproj = float(np.max(np.linalg.norm(projected - destination, axis=1)))
    if reproj > MAX_HOMOGRAPHY_REPROJ_PX:
        raise ValueError(
            f"Homography reprojection error {reproj:.2f} px exceeds {MAX_HOMOGRAPHY_REPROJ_PX} px."
        )
    condition = float(np.linalg.cond(homography))
    if not np.isfinite(condition) or condition > 1.0e8:
        raise ValueError(f"Homography is ill-conditioned (cond={condition:.2e}).")
    inverse = np.linalg.inv(homography)
    width_mm = float(destination[1, 0])
    height_mm = float(destination[3, 1])
    scale = 2.0
    warp_w = max(MIN_WARP_WIDTH_PX, int(round(width_mm * scale)))
    warp_h = max(MIN_WARP_HEIGHT_PX, int(round(height_mm * scale)))
    return PerspectiveModel(
        H_pixel_to_mm=homography,
        H_mm_to_pixel=inverse,
        destination_mm=destination.astype(np.float64),
        warp_size_px=(warp_w, warp_h),
        reprojection_error_px=reproj,
        condition_number=condition,
    )


def warp_workspace(frame_bgr, detection: WorkspaceDetection, model: PerspectiveModel):
    """Rectify the quadrilateral of marker centres into an orthographic view."""
    source = detection.ordered_centers_px.astype(np.float32)
    dest_px = np.array(
        [
            [0.0, 0.0],
            [model.warp_size_px[0] - 1, 0.0],
            [model.warp_size_px[0] - 1, model.warp_size_px[1] - 1],
            [0.0, model.warp_size_px[1] - 1],
        ],
        dtype=np.float32,
    )
    warp = cv2.getPerspectiveTransform(source, dest_px)
    rectified = cv2.warpPerspective(frame_bgr, warp, model.warp_size_px)
    return rectified, warp
