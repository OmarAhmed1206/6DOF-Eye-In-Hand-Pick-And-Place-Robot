"""Shared settings for the USB camera mounted on the gripper."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = PROJECT_ROOT / "data" / "calibration"
DEFAULT_TABLE_CALIBRATION_PATH = CALIBRATION_DIR / "mounted_camera_table_plane.json"

# Verified on 2026-09-18: index 0 is the newly connected USB camera. Index 1
# is the laptop's built-in HD Webcam. Camera indices can change after unplugging
# hardware, so confirm the view before any calibration.
DEFAULT_CAMERA_INDEX = 0
DEFAULT_FRAME_WIDTH = 1280
DEFAULT_FRAME_HEIGHT = 720
DEFAULT_CAMERA_FPS = 30
DEFAULT_CAMERA_FOURCC = "MJPG"
FAST_FRAME_WIDTH = 640
FAST_FRAME_HEIGHT = 360

# The lens-to-gripper-tip measurement is a physical cross-check only. It is not
# enough to compute the 3-D camera transform, so autonomous motion never uses
# it as a substitute for the table-plane calibration.
MEASURED_LENS_TO_GRIPPER_TIP_MM = 106.0
CAMERA_BOARD_WIDTH_MM = 32.0
CAMERA_BODY_LENGTH_MM = 53.0
LENS_FOCAL_LENGTH_SETTING_MM = 2.8
