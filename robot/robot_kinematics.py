"""
Robot Kinematics — Unified FK/IK interface for 5-DOF robot arm.

Wraps forward_kinematics.py and inverse_kinematics.py into a single
clean interface. Does NOT duplicate any math — just imports and
orchestrates.

DH Model (from CAD — authoritative):
    J1: a=20.499 mm, α=+90°, d=0
    J2: a=104.000 mm, α=0°,  d=0
    J3: a=117.999 mm, α=0°,  d=0
    J4: a=0.300 mm*,  α=+90°, d=63.714 mm*   (* provisional)
    J5: a=14.750 mm,  α=+90°, d=0

J6 (gripper) is NOT part of this kinematic chain.
"""

import numpy as np
from .forward_kinematics import forward_kinematics, position_from_fk, DH
from .inverse_kinematics import (
    inverse_kinematics_position,
    DEFAULT_JOINT_LIMITS_DEG,
)


class RobotKinematics:
    """
    Single entry point for all FK/IK operations.

    Parameters
    ----------
    joint_limits_deg : array-like, shape (5, 2), optional
        Per-joint [min, max] in degrees.
        Defaults to DEFAULT_JOINT_LIMITS_DEG.
    """

    def __init__(self, joint_limits_deg=None):
        # Store the DH table for reference (read-only from forward_kinematics)
        self.dh_params = DH

        if joint_limits_deg is not None:
            self.joint_limits = np.asarray(joint_limits_deg, dtype=float)
        else:
            self.joint_limits = DEFAULT_JOINT_LIMITS_DEG.copy()

    # ── Forward Kinematics ──────────────────────────────────

    def forward(self, joint_angles_deg):
        """
        Compute FK for the given joint angles.

        Parameters
        ----------
        joint_angles_deg : array-like, shape (5,)
            [J1, J2, J3, J4, J5] in degrees.

        Returns
        -------
        dict with keys:
            xyz             : ndarray(3,) — end-effector position (mm)
            rotation_matrix : ndarray(3,3) — end-effector orientation
            T               : ndarray(4,4) — full homogeneous transform
            transforms      : list of ndarray(4,4) — per-joint transforms
            cumulative      : list of ndarray(4,4) — cumulative transforms
        """
        T, transforms, cumulative = forward_kinematics(joint_angles_deg)

        return {
            "xyz": T[:3, 3].copy(),
            "rotation_matrix": T[:3, :3].copy(),
            "T": T.copy(),
            "transforms": transforms,
            "cumulative": cumulative,
        }

    # ── Inverse Kinematics ──────────────────────────────────

    def inverse(
        self,
        target_xyz_mm,
        initial_guess_deg=None,
        prefer_current=True,
        max_position_error_mm=0.5,
        num_restarts=5,
    ):
        """
        Compute IK for the given target position.

        Parameters
        ----------
        target_xyz_mm : array-like, shape (3,)
            Desired [X, Y, Z] in mm.

        initial_guess_deg : array-like, shape (5,), optional
            Starting angles / preferred configuration.

        prefer_current : bool
            Bias solution toward initial_guess.

        max_position_error_mm : float
            Reject solutions worse than this.

        num_restarts : int
            Number of random restart attempts.

        Returns
        -------
        dict — same structure as inverse_kinematics_position().
        """
        return inverse_kinematics_position(
            target_xyz_mm,
            initial_guess_deg=initial_guess_deg,
            joint_limits_deg=self.joint_limits,
            prefer_current=prefer_current,
            max_position_error_mm=max_position_error_mm,
            num_restarts=num_restarts,
        )

    # ── IK Verification ────────────────────────────────────

    def verify_ik(self, target_xyz_mm, **ik_kwargs):
        """
        Run IK, then FK, and compare. Returns the full IK result
        plus verification data.

        Returns
        -------
        dict with all IK keys plus:
            verification_xyz_mm : ndarray(3,) — FK of the IK solution
            verification_error_mm : float     — FK vs target distance
        """
        ik_result = self.inverse(target_xyz_mm, **ik_kwargs)

        # Run the IK solution back through FK
        fk_result = self.forward(ik_result["angles_deg"])
        verify_xyz = fk_result["xyz"]
        verify_error = np.linalg.norm(verify_xyz - np.asarray(target_xyz_mm))

        ik_result["verification_xyz_mm"] = verify_xyz
        ik_result["verification_error_mm"] = verify_error

        return ik_result

    # ── Workspace Check ─────────────────────────────────────

    def workspace_check(self, target_xyz_mm):
        """
        Quick check: is the target likely reachable?

        Uses FK sampling at joint-limit corners, NOT sum-of-links.

        Returns
        -------
        dict with keys:
            reachable   : bool
            max_reach   : float (mm) — estimated from FK sampling
            target_dist : float (mm)
        """
        from .inverse_kinematics import _check_reachability

        is_reachable, max_reach, target_dist = _check_reachability(
            np.asarray(target_xyz_mm, dtype=float), self.joint_limits
        )

        return {
            "reachable": is_reachable,
            "max_reach_mm": max_reach,
            "target_dist_mm": target_dist,
        }

    # ── Convenience ─────────────────────────────────────────

    def home_position_xyz(self):
        """FK of the all-zeros (home) configuration."""
        return self.forward(np.zeros(5))["xyz"]

    def __repr__(self):
        home = self.home_position_xyz()
        return (
            f"RobotKinematics(5-DOF, "
            f"home=[{home[0]:.1f}, {home[1]:.1f}, {home[2]:.1f}] mm)"
        )
