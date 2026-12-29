"""Convert a box pixel into workspace millimetres, then cross-check with a camera ray."""

from __future__ import annotations

import numpy as np

from industrial_eye_in_hand.perspective_transform import PerspectiveModel

MAX_HOMOGRAPHY_RAY_DISAGREE_MM = 12.0


def pixel_to_workspace_mm(pixel_xy, model: PerspectiveModel) -> np.ndarray:
    """Apply H so that marker 0 is (0,0) mm and X runs toward marker 1."""
    pixel = np.asarray(pixel_xy, dtype=np.float64).reshape(1, 1, 2)
    homogeneous = np.array([pixel[0, 0, 0], pixel[0, 0, 1], 1.0], dtype=np.float64)
    mapped = model.H_pixel_to_mm @ homogeneous
    if abs(mapped[2]) < 1e-9:
        raise ValueError("Homography mapped the box pixel to infinity.")
    xy = mapped[:2] / mapped[2]
    width = float(model.destination_mm[1, 0])
    height = float(model.destination_mm[3, 1])
    margin = 8.0
    if not (-margin <= xy[0] <= width + margin and -margin <= xy[1] <= height + margin):
        raise ValueError(
            f"Box workspace coordinate {xy} mm is outside the marker rectangle "
            f"0..{width:.1f} x 0..{height:.1f} mm."
        )
    return np.array([xy[0], xy[1], 0.0], dtype=np.float64)


def camera_ray_to_workspace_plane(
    pixel_xy,
    camera_matrix,
    T_camera_workspace: np.ndarray,
) -> np.ndarray:
    """Intersect the calibrated camera ray with workspace Z=0."""
    pixel = np.asarray(pixel_xy, dtype=np.float64)
    ray_camera = np.linalg.inv(camera_matrix) @ np.array([pixel[0], pixel[1], 1.0])
    T_workspace_camera = np.linalg.inv(T_camera_workspace)
    origin = T_workspace_camera[:3, 3]
    direction = T_workspace_camera[:3, :3] @ ray_camera
    if abs(direction[2]) < 1e-9:
        raise ValueError("Camera ray is parallel to the workspace plane.")
    distance = -origin[2] / direction[2]
    if distance <= 0.0:
        raise ValueError("Camera ray intersects the table behind the camera.")
    return origin + distance * direction


def verified_workspace_point(
    pixel_xy,
    model: PerspectiveModel,
    camera_matrix,
    T_camera_workspace: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return homography point, ray point, and disagreement in millimetres."""
    from_h = pixel_to_workspace_mm(pixel_xy, model)
    from_ray = camera_ray_to_workspace_plane(pixel_xy, camera_matrix, T_camera_workspace)
    from_ray[2] = 0.0
    disagree = float(np.linalg.norm(from_h[:2] - from_ray[:2]))
    if disagree > MAX_HOMOGRAPHY_RAY_DISAGREE_MM:
        raise ValueError(
            f"Homography and camera-ray millimetre estimates disagree by {disagree:.1f} mm."
        )
    blended = 0.5 * (from_h + from_ray)
    blended[2] = 0.0
    return blended, from_ray, disagree
