"""Detect and validate four unique ArUco markers that frame the workspace."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

REQUIRED_MARKER_IDS = (0, 1, 2, 3)
DICTIONARY_NAME = "DICT_4X4_50"
MARKER_LENGTH_MM = 50.0
# OpenCV corner order for each marker: 0=TL, 1=TR, 2=BR, 3=BL.
CORNER_TL, CORNER_TR, CORNER_BR, CORNER_BL = 0, 1, 2, 3


@dataclass(frozen=True)
class DetectedMarker:
    marker_id: int
    corners_px: np.ndarray
    center_px: np.ndarray
    rvec: np.ndarray
    tvec_mm: np.ndarray
    T_camera_marker: np.ndarray
    area_px: float


@dataclass(frozen=True)
class WorkspaceDetection:
    markers: dict[int, DetectedMarker]
    ordered_centers_px: np.ndarray
    ordered_ids: tuple[int, int, int, int]


def _dictionary():
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY_NAME))


def _detect_raw(frame_bgr: np.ndarray):
    dictionary = _dictionary()
    parameters = cv2.aruco.DetectorParameters()
    parameters.minMarkerPerimeterRate = 0.015
    parameters.maxMarkerPerimeterRate = 4.0
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    if hasattr(cv2.aruco, "detectMarkers"):
        return cv2.aruco.detectMarkers(frame_bgr, dictionary, parameters=parameters)
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    return detector.detectMarkers(frame_bgr)


def _pose_from_corners(corners_px, camera_matrix, dist_coeffs):
    half = MARKER_LENGTH_MM / 2.0
    object_points = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )
    ok, rvec, tvec = cv2.solvePnP(
        object_points,
        np.asarray(corners_px, dtype=np.float64),
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        raise ValueError("solvePnP failed for a detected ArUco marker.")
    rotation, _ = cv2.Rodrigues(rvec)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = tvec.reshape(3)
    return rvec.reshape(3), tvec.reshape(3), transform


def marker_corners_are_ordered(corners_px: np.ndarray) -> bool:
    """Reject degenerate corners while allowing normal camera rotation."""
    corners = np.asarray(corners_px, dtype=float).reshape(4, 2)
    if abs(float(cv2.contourArea(corners.astype(np.float32)))) < 40.0:
        return False
    # A valid printed marker may rotate in the image. The old x/y-direction
    # test rejected that normal case even when its contour and pose were good.
    edge_lengths = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    if np.any(edge_lengths < 2.0):
        return False
    return True


def detect_four_markers(frame_bgr, camera_matrix, dist_coeffs) -> WorkspaceDetection:
    """Require IDs 0,1,2,3 exactly once, with valid corner order and poses."""
    corners_list, ids, _ = _detect_raw(frame_bgr)
    if ids is None or len(ids) == 0:
        raise ValueError("No ArUco markers detected.")
    ids = ids.flatten().astype(int)
    found: dict[int, DetectedMarker] = {}
    for corners, marker_id in zip(corners_list, ids):
        if marker_id not in REQUIRED_MARKER_IDS:
            raise ValueError(f"Unexpected marker ID {marker_id}. Expected only 0,1,2,3.")
        if marker_id in found:
            raise ValueError(f"Marker ID {marker_id} was detected more than once.")
        pts = corners.reshape(4, 2)
        if not marker_corners_are_ordered(pts):
            raise ValueError(f"Marker ID {marker_id} has invalid corner ordering.")
        rvec, tvec, transform = _pose_from_corners(pts, camera_matrix, dist_coeffs)
        found[marker_id] = DetectedMarker(
            marker_id=marker_id,
            corners_px=pts.copy(),
            center_px=pts.mean(axis=0),
            rvec=rvec,
            tvec_mm=tvec,
            T_camera_marker=transform,
            area_px=float(cv2.contourArea(pts.astype(np.float32))),
        )
    missing = [marker_id for marker_id in REQUIRED_MARKER_IDS if marker_id not in found]
    if missing:
        raise ValueError(f"Missing required marker IDs: {missing}.")
    ordered = np.vstack([found[marker_id].center_px for marker_id in REQUIRED_MARKER_IDS])
    return WorkspaceDetection(
        markers=found,
        ordered_centers_px=ordered,
        ordered_ids=REQUIRED_MARKER_IDS,
    )


def workspace_quad_px(detection: WorkspaceDetection) -> np.ndarray:
    """Quadrilateral of marker centres in ID order 0,1,2,3 (TL,TR,BR,BL)."""
    return detection.ordered_centers_px.copy()
