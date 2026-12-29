"""Motion safety gates. No serial command is issued from this module."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_FORWARD_X_MM = 35.0
MAX_ABS_Y_MM = 220.0
MIN_GRASP_Z_MM = 2.0
MAX_GRASP_Z_MM = 90.0
MIN_LINK_SEPARATION_MM = 12.0
MAX_IK_VERIFY_ERROR_MM = 2.0


@dataclass
class SafetyReport:
    ok: bool
    reasons: list[str]

    def fail(self, message: str) -> None:
        self.ok = False
        self.reasons.append(message)


def empty_ok() -> SafetyReport:
    return SafetyReport(ok=True, reasons=[])


def check_joint_limits(angles_deg, joint_limits) -> SafetyReport:
    report = empty_ok()
    angles = np.asarray(angles_deg, dtype=float)
    limits = np.asarray(joint_limits, dtype=float)
    for index, angle in enumerate(angles):
        low, high = limits[index]
        if angle < low or angle > high:
            report.fail(
                f"J{index + 1}={angle:.2f} deg is outside [{low:.2f}, {high:.2f}]."
            )
    return report


def check_workspace_box(base_xyz_mm, workspace_xy_mm, destination_mm) -> SafetyReport:
    report = empty_ok()
    x, y, z = np.asarray(base_xyz_mm, dtype=float)
    if x < MIN_FORWARD_X_MM:
        report.fail(
            f"Target X={x:.1f} mm is behind/through the base (min {MIN_FORWARD_X_MM} mm)."
        )
    if abs(y) > MAX_ABS_Y_MM:
        report.fail(f"Target Y={y:.1f} mm exceeds |Y|<{MAX_ABS_Y_MM} mm.")
    if not (MIN_GRASP_Z_MM <= z <= MAX_GRASP_Z_MM):
        report.fail(
            f"Target Z={z:.1f} mm is outside table band "
            f"{MIN_GRASP_Z_MM}..{MAX_GRASP_Z_MM} mm."
        )
    width = float(destination_mm[1, 0])
    height = float(destination_mm[3, 1])
    wx, wy = workspace_xy_mm[:2]
    if wx < -5.0 or wy < -5.0 or wx > width + 5.0 or wy > height + 5.0:
        report.fail(
            f"Workspace point ({wx:.1f},{wy:.1f}) mm is outside the marker rectangle."
        )
    return report


def check_self_collision(kinematics, angles_deg) -> SafetyReport:
    """Reject folded-into-base and intersecting-link configurations from FK samples."""
    report = empty_ok()
    fk = kinematics.forward(angles_deg)
    tcp = fk["xyz"]
    if tcp[0] < MIN_FORWARD_X_MM:
        report.fail(
            f"FK TCP X={tcp[0]:.1f} mm would put the gripper into/behind the base."
        )
    if tcp[2] < 0.0:
        report.fail(f"FK TCP Z={tcp[2]:.1f} mm is below the base plane.")
    points = [T[:3, 3] for T in fk["cumulative"]]
    for first in range(len(points)):
        for second in range(first + 2, len(points)):
            separation = float(np.linalg.norm(points[first] - points[second]))
            if separation < MIN_LINK_SEPARATION_MM:
                report.fail(
                    f"FK frames {first} and {second} are only {separation:.1f} mm apart."
                )
    angles = np.asarray(angles_deg, dtype=float)
    # Wrist folding into the shoulder/base: extreme J2 down with J4 curled in.
    if angles[1] < -42.0 and angles[3] > 20.0:
        report.fail("Wrist-up with shoulder-down would fold the gripper into the arm.")
    return report


def check_ik_solution(ik_result, target_xyz_mm) -> SafetyReport:
    report = empty_ok()
    if not ik_result.get("success"):
        report.fail(f"IK failed: {ik_result.get('message', 'no solution')}.")
        return report
    error = float(ik_result.get("verification_error_mm", np.inf))
    if error > MAX_IK_VERIFY_ERROR_MM:
        report.fail(
            f"IK verification error {error:.2f} mm exceeds {MAX_IK_VERIFY_ERROR_MM} mm."
        )
    fk_xyz = np.asarray(ik_result.get("verification_xyz_mm", [np.nan, np.nan, np.nan]))
    if fk_xyz[0] < MIN_FORWARD_X_MM:
        report.fail("Verified IK pose still points the TCP into the base.")
    delta = np.linalg.norm(fk_xyz - np.asarray(target_xyz_mm, dtype=float))
    if delta > MAX_IK_VERIFY_ERROR_MM:
        report.fail(f"FK of IK solution is {delta:.2f} mm from the requested target.")
    return report


def merge(*reports: SafetyReport) -> SafetyReport:
    combined = empty_ok()
    for report in reports:
        if not report.ok:
            combined.ok = False
            combined.reasons.extend(report.reasons)
    return combined
