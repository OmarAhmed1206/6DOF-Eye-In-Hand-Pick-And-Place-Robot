"""
Inverse Kinematics — Numerical position-only IK for 5-DOF robot arm.

Uses scipy.optimize.least_squares internally with the FK model.
Solves: target [X, Y, Z] → [J1, J2, J3, J4, J5] in degrees.

Does NOT yet solve end-effector orientation (future extension).
J6 (gripper) is handled separately — not part of this chain.
"""

import numpy as np
from scipy.optimize import least_squares
from .forward_kinematics import forward_kinematics, position_from_fk

# ============================================================
# DEFAULT JOINT LIMITS (degrees)
# ============================================================
# Calibrated 2026-09-05 from physical PWM limit testing.
# Derived using us_per_degree = 11.61 (from J4 90-deg reference).
# Direction-corrected 2026-09-06 to align with DH conventions.
# ============================================================
DEFAULT_JOINT_LIMITS_DEG = np.array([
    [ -86.1,   86.1],   # J1 — base rotation (dir=+1, symmetric)
    [ -50.0,   51.7],   # J2 — shoulder      (dir=-1, limits swapped)
    [ -34.5,  133.5],   # J3 — elbow          (dir=+1, unchanged)
    [-118.0,   34.5],   # J4 — wrist pitch    (dir=-1, limits swapped)
    [  -4.3,  168.0],   # J5 — wrist roll     (dir=+1, unchanged)
], dtype=float)


def _check_reachability(target_xyz_mm, joint_limits_deg):
    """
    Quick reachability check using the actual FK model.

    Instead of using sum-of-link-lengths (which is inaccurate for robots
    with non-zero d offsets and complex geometry), we sample the FK at
    the joint-limit corners to estimate the workspace boundary.

    Returns (is_likely_reachable, max_reach_mm, target_dist_mm).
    """
    target_dist = np.linalg.norm(target_xyz_mm)

    # Sample FK at extremes to estimate the actual max reach.
    # Test fully-extended configurations along various directions.
    max_reach = 0.0
    sample_configs = [
        # All zeros (home)
        np.zeros(5),
        # Fully extended forward: shoulder up, elbow straight
        [0, joint_limits_deg[1, 0], 0, 0, 0],
        [0, joint_limits_deg[1, 1], 0, 0, 0],
        # Elbow extremes
        [0, 0, joint_limits_deg[2, 0], 0, 0],
        [0, 0, joint_limits_deg[2, 1], 0, 0],
        # Combinations
        [0, joint_limits_deg[1, 0], joint_limits_deg[2, 0], 0, 0],
        [0, joint_limits_deg[1, 1], joint_limits_deg[2, 0], 0, 0],
        [0, joint_limits_deg[1, 0], joint_limits_deg[2, 1], 0, 0],
        [0, joint_limits_deg[1, 1], joint_limits_deg[2, 1], 0, 0],
        # With wrist extended
        [0, joint_limits_deg[1, 0], joint_limits_deg[2, 0],
         joint_limits_deg[3, 0], 0],
        [0, joint_limits_deg[1, 1], joint_limits_deg[2, 1],
         joint_limits_deg[3, 1], 0],
    ]

    for cfg in sample_configs:
        try:
            pos = position_from_fk(cfg)
            dist = np.linalg.norm(pos)
            if dist > max_reach:
                max_reach = dist
        except Exception:
            continue

    # Add 10% margin because sampling doesn't guarantee we found the true max
    is_likely_reachable = target_dist <= max_reach * 1.10

    return is_likely_reachable, max_reach, target_dist


def inverse_kinematics_position(
    target_xyz_mm,
    initial_guess_deg=None,
    joint_limits_deg=None,
    prefer_current=True,
    max_position_error_mm=0.5,
    num_restarts=5,
):
    """
    Numerical position-only IK.

    Parameters
    ----------
    target_xyz_mm : array-like, shape (3,)
        Desired end-effector position [X, Y, Z] in mm.

    initial_guess_deg : array-like, shape (5,), optional
        Starting joint angles for the optimizer. Also used as the
        "preferred configuration" when prefer_current=True.
        Defaults to all zeros (home pose).

    joint_limits_deg : array-like, shape (5, 2), optional
        Per-joint [min, max] in degrees. Defaults to
        DEFAULT_JOINT_LIMITS_DEG.

    prefer_current : bool
        If True, adds a small regularization term that biases the
        solution toward initial_guess_deg. This prevents random
        jumps between elbow-up / elbow-down configurations.

    max_position_error_mm : float
        Solutions with position error above this threshold are
        rejected (success=False).

    num_restarts : int
        Number of random restarts in addition to initial_guess.
        More restarts → better chance of finding the global minimum,
        but slower.

    Returns
    -------
    dict with keys:
        angles_deg        : ndarray(5,) — joint angles in degrees
        target_xyz_mm     : ndarray(3,) — the requested target
        achieved_xyz_mm   : ndarray(3,) — FK result of the solution
        position_error_mm : float       — Euclidean distance (mm)
        success           : bool        — True if error < threshold
        message           : str         — description of outcome
        reachable         : bool        — reachability pre-check result
    """
    target = np.asarray(target_xyz_mm, dtype=float)
    if target.shape != (3,):
        raise ValueError("Target must be [x, y, z].")

    # --- Joint limits ---
    if joint_limits_deg is None:
        limits = DEFAULT_JOINT_LIMITS_DEG.copy()
    else:
        limits = np.asarray(joint_limits_deg, dtype=float)
        if limits.shape != (5, 2):
            raise ValueError("joint_limits_deg must have shape (5, 2).")

    # --- Initial guess ---
    if initial_guess_deg is None:
        guess = np.zeros(5, dtype=float)
    else:
        guess = np.asarray(initial_guess_deg, dtype=float)
    if guess.shape != (5,):
        raise ValueError("Initial guess must contain 5 angles.")

    # --- Reachability pre-check ---
    is_reachable, max_reach, target_dist = _check_reachability(target, limits)
    if not is_reachable:
        # Still attempt IK (the sampling is not exhaustive), but warn
        pass

    # --- Regularization weight ---
    # Very small so it doesn't compromise position accuracy,
    # but enough to bias toward the preferred configuration.
    reg_weight = 0.001 if prefer_current else 0.0

    def _solve(x0):
        """Run one least_squares solve from starting point x0."""
        def residual(q_deg):
            current_xyz = position_from_fk(q_deg)
            pos_error = (current_xyz - target) / 100.0  # scale for optimizer

            if reg_weight > 0:
                config_penalty = reg_weight * (q_deg - guess) / 180.0
                return np.concatenate([pos_error, config_penalty])
            return pos_error

        result = least_squares(
            residual,
            x0=x0,
            bounds=(limits[:, 0], limits[:, 1]),
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=5000,
        )

        sol = result.x
        achieved = position_from_fk(sol)
        err = np.linalg.norm(achieved - target)
        return sol, achieved, err, result.success, result.message

    # --- Multi-start: try initial guess + random seeds ---
    best_sol = None
    best_achieved = None
    best_err = float("inf")
    best_success = False
    best_msg = ""

    # Candidate starting points
    candidates = [guess.copy()]

    # Add random seeds within joint limits
    rng = np.random.default_rng(42)
    for _ in range(num_restarts):
        rand_start = rng.uniform(limits[:, 0], limits[:, 1])
        candidates.append(rand_start)

    for x0 in candidates:
        try:
            sol, achieved, err, success, msg = _solve(x0)
            if err < best_err:
                best_sol = sol
                best_achieved = achieved
                best_err = err
                best_success = success
                best_msg = msg
        except Exception:
            continue

    if best_sol is None:
        return {
            "angles_deg": np.zeros(5),
            "target_xyz_mm": target,
            "achieved_xyz_mm": np.zeros(3),
            "position_error_mm": float("inf"),
            "success": False,
            "message": "All IK solver attempts failed.",
            "reachable": is_reachable,
        }

    # --- Validate solution ---
    if best_err > max_position_error_mm:
        final_success = False
        final_msg = (
            f"IK solution rejected: position error {best_err:.4f} mm "
            f"exceeds threshold {max_position_error_mm} mm. "
            f"Optimizer message: {best_msg}"
        )
    else:
        final_success = True
        final_msg = (
            f"IK converged. Position error: {best_err:.6e} mm. "
            f"Optimizer: {best_msg}"
        )

    if not is_reachable and final_success:
        final_msg += (
            f" WARNING: target distance ({target_dist:.1f} mm) is near or "
            f"beyond estimated max reach ({max_reach:.1f} mm)."
        )

    return {
        "angles_deg": best_sol,
        "target_xyz_mm": target,
        "achieved_xyz_mm": best_achieved,
        "position_error_mm": best_err,
        "success": final_success,
        "message": final_msg,
        "reachable": is_reachable,
    }
