import numpy as np

DH = [
    {"name": "J1", "a": 20.499, "alpha": 90.0, "d": 0.0},
    {"name": "J2", "a": 104.000, "alpha": 0.0, "d": 0.0},
    {"name": "J3", "a": 117.999, "alpha": 0.0, "d": 0.0},
    {"name": "J4", "a": 0.300, "alpha": 90.0, "d": 63.714},
    {"name": "J5", "a": 14.750, "alpha": 90.0, "d": 0.0},
]

def dh_transform(theta_deg, a, alpha_deg, d):
    theta = np.deg2rad(theta_deg)
    alpha = np.deg2rad(alpha_deg)

    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)

    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=float)

def forward_kinematics(joint_angles_deg):
    q = np.asarray(joint_angles_deg, dtype=float)
    if q.shape != (5,):
        raise ValueError("Expected [J1, J2, J3, J4, J5].")

    T = np.eye(4)
    transforms = []
    cumulative = []

    for angle, row in zip(q, DH):
        Ti = dh_transform(angle, row["a"], row["alpha"], row["d"])
        transforms.append(Ti)
        T = T @ Ti
        cumulative.append(T.copy())

    return T, transforms, cumulative

def position_from_fk(joint_angles_deg):
    T05, _, _ = forward_kinematics(joint_angles_deg)
    return T05[:3, 3]
