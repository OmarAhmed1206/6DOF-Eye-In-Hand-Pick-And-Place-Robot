"""
Servo Mapping — Convert between mathematical angles and PWM values.

Uses configuration from servo_config.py.
Handles clamping to safe limits.
"""

from .servo_config import JOINT_CONFIG

def angle_to_pwm(joint_name: str, angle_deg: float) -> int:
    """
    Convert a mathematical joint angle (degrees) to a servo PWM pulse (µs).
    
    Formula:
      PWM = HOME_PWM + (angle * DIRECTION * US_PER_DEGREE)
      
    Then clamps to [MIN_PWM, MAX_PWM].
    """
    if joint_name not in JOINT_CONFIG:
        raise ValueError(f"Unknown joint: {joint_name}")
        
    cfg = JOINT_CONFIG[joint_name]
    
    # Calculate raw PWM
    offset = angle_deg * cfg["direction"] * cfg["us_per_degree"]
    raw_pwm = cfg["home_pwm_us"] + offset
    
    # Clamp to safe limits
    clamped_pwm = max(cfg["min_pwm_us"], min(cfg["max_pwm_us"], raw_pwm))
    
    return int(round(clamped_pwm))

def pwm_to_angle(joint_name: str, pwm_us: int) -> float:
    """
    Reverse conversion: PWM µs to mathematical angle (degrees).
    """
    if joint_name not in JOINT_CONFIG:
        raise ValueError(f"Unknown joint: {joint_name}")
        
    cfg = JOINT_CONFIG[joint_name]
    
    # Inverse formula:
    # angle = (PWM - HOME_PWM) / (DIRECTION * US_PER_DEGREE)
    offset = pwm_us - cfg["home_pwm_us"]
    angle = offset / (cfg["direction"] * cfg["us_per_degree"])
    
    return float(angle)

def angles_to_pwm_all(angles_list) -> dict:
    """
    Convert a list/array of 5 angles into a dictionary of PWM values.
    
    Parameters
    ----------
    angles_list : array-like, shape (5,)
        [J1, J2, J3, J4, J5] angles in degrees
        
    Returns
    -------
    dict
        {"J1": pwm1, "J2": pwm2, ...}
    """
    if len(angles_list) != 5:
        raise ValueError("Expected exactly 5 angles.")
        
    return {
        "J1": angle_to_pwm("J1", angles_list[0]),
        "J2": angle_to_pwm("J2", angles_list[1]),
        "J3": angle_to_pwm("J3", angles_list[2]),
        "J4": angle_to_pwm("J4", angles_list[3]),
        "J5": angle_to_pwm("J5", angles_list[4]),
    }
