"""
Servo Configuration — Central hardware constants for the robot arm.

ALL calibration values are isolated here so the robot can be
recalibrated by editing ONE file.

Calibration values below are the current measured hardware settings.
Re-run the calibration tools after any mechanical or wiring change.
"""

# ============================================================
# PCA9685 CONFIGURATION
# ============================================================
PCA_ADDRESS = 0x40
PCA_FREQUENCY_HZ = 50          # 50 Hz → 20,000 µs period
PCA_PERIOD_US = 20_000
PCA_RESOLUTION = 4096           # 12-bit

# ============================================================
# ESP32 I2C PINS
# ============================================================
I2C_SDA_PIN = 21
I2C_SCL_PIN = 22

# ============================================================
# SERIAL COMMUNICATION
# ============================================================
SERIAL_BAUDRATE = 115200
SERIAL_TIMEOUT_S = 2.0

# ============================================================
# JOINT SERVO CONFIGURATION
# ============================================================
#
# home_pwm_us   : PWM value (µs) that corresponds to the
#                 mathematical 0° position for this joint.
#
# direction     : +1 means increasing PWM = positive math angle.
#                 -1 means increasing PWM = negative math angle.
#                 Verified values are recorded per joint below.
#
# us_per_degree : How many microseconds of PWM change corresponds
#                 to 1 degree of servo rotation.
#                 Current value is based on the 2026-09-05
#                 calibration note recorded in each joint.
#
# min_pwm_us /  : Absolute safe PWM limits to prevent mechanical
# max_pwm_us      damage. Clamped before sending to PCA9685.
#
# min_angle_deg / : Angle limits for IK. These should match the
# max_angle_deg     values in inverse_kinematics.py.
#                   They are derived from PWM limits, home PWM,
#                   direction, and us_per_degree.
#
# pca_channel   : PCA9685 output channel for this servo.
#                 Authoritative mapping from hardware wiring.
#

JOINT_CONFIG = {
    "J1": {
        "home_pwm_us": 1500,
        "direction": +1,            # Fixed 2026-09-06: DH +J1=LEFT, +PWM=LEFT, match
        "us_per_degree": 11.61,     # Calibrated 2026-09-05 (1045us / 90deg)
        "min_pwm_us": 500,
        "max_pwm_us": 2500,
        "min_angle_deg": -86.1,
        "max_angle_deg": 86.1,
        "pca_channel": 0,
    },
    "J2": {
        "home_pwm_us": 1100,
        "direction": -1,            # Fixed 2026-09-06: DH +J2=UP, +PWM=DOWN, opposite
        "us_per_degree": 11.61,     # Calibrated 2026-09-05 (1045us / 90deg)
        "min_pwm_us": 500,
        "max_pwm_us": 1680,
        "min_angle_deg": -50.0,     # at max_pwm: (1680-1100)/(-11.61) = -49.96
        "max_angle_deg": 51.7,      # at min_pwm: (500-1100)/(-11.61) = +51.7
        "pca_channel": 3,
    },
    "J3": {
        "home_pwm_us": 950,
        "direction": +1,            # Calibrated 2026-09-04
        "us_per_degree": 11.61,     # Calibrated 2026-09-05 (1045us / 90deg)
        "min_pwm_us": 550,
        "max_pwm_us": 2500,
        "min_angle_deg": -34.5,     # at min_pwm: (550-950)/(+11.61) = -34.5
        "max_angle_deg": 133.5,
        "pca_channel": 6,
    },
    "J4": {
        "home_pwm_us": 900,
        "direction": -1,            # Fixed 2026-09-06: DH +J4=UP, +PWM=DOWN, opposite
        "us_per_degree": 11.61,     # Calibrated 2026-09-05 (1045us / 90deg)
        "min_pwm_us": 500,
        "max_pwm_us": 2270,
        "min_angle_deg": -118.0,    # at max_pwm: (2270-900)/(-11.61) = -118.0
        "max_angle_deg": 34.5,      # at min_pwm: (500-900)/(-11.61) = +34.5
        "pca_channel": 13,
    },
    "J5": {
        "home_pwm_us": 550,
        "direction": +1,            # Calibrated 2026-09-04
        "us_per_degree": 11.61,     # Calibrated 2026-09-05 (1045us / 90deg)
        "min_pwm_us": 500,
        "max_pwm_us": 2500,
        "min_angle_deg": -4.3,
        "max_angle_deg": 168.0,
        "pca_channel": 14,
    },
}

# ============================================================
# GRIPPER (J6) — separate from kinematic chain
# ============================================================
GRIPPER_CONFIG = {
    "open_pwm_us": 1200,
    "closed_pwm_us": 1600,
    "pca_channel": 15,
}

# ============================================================
# DH PARAMETERS — from Fusion 360 CAD (authoritative)
# ============================================================
# These are the SAME values used in forward_kinematics.py.
# Duplicated here for reference so all robot constants live
# in one place, but the FK module is the source of truth.
#
# J4 values (a=0.300, d=63.714) are PROVISIONAL — they were
# derived from CAD geometry that may need re-measurement.
DH_PARAMS = [
    {"name": "J1", "a": 20.499, "alpha": 90.0,  "d": 0.0},
    {"name": "J2", "a": 104.000, "alpha": 0.0,   "d": 0.0},
    {"name": "J3", "a": 117.999, "alpha": 0.0,   "d": 0.0},
    {"name": "J4", "a": 0.300,   "alpha": 90.0,  "d": 63.714},   # PROVISIONAL
    {"name": "J5", "a": 14.750,  "alpha": 90.0,  "d": 0.0},
]
