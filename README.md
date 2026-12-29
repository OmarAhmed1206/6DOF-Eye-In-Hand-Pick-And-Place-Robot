# 6-DOF Eye-in-Hand Autonomous Pick & Place Robot

An autonomous **6-DOF robotic arm** with an **eye-in-hand USB camera** that detects colored blocks (**Red, Green, Blue, Black**) inside a dynamically calibrated **4-marker ArUco workspace**, plans collision-safe joint angles using **4-Point Inverse-Distance Weighted (IDW) interpolation + DH kinematics**, and executes **S-curve smoothed motion** over an **ESP32 + PCA9685** servo controller.

> **Interactive Engineering Masterclass:** Open [`docs/project_masterclass.html`](docs/project_masterclass.html) in any browser for a complete, line-by-line interactive guide covering every algorithm, coordinate transform, and hardware lesson learned.

---

## System Architecture

```mermaid
flowchart LR
    A[Vision Home<br/>0, 20, 22, -100, 0] --> B[USB Camera + Undistort<br/>camera_calibration.npz]
    B --> C[4 ArUco Markers IDs 0-3<br/>solvePnP + Homography]
    C --> D[YOLOv8 Shape Detector<br/>+ HSV Color Classifier]
    D --> E[4-Point IDW Interpolator<br/>+ Right-Side Z Jacobian Fix]
    E --> F[Safety Gates<br/>Limits &amp; Workspace]
    F --> G[Cosine S-Curve Serial PWM<br/>ESP32 + PCA9685 @ 50Hz]
```

---

## Hardware & Software Stack

| Layer | Technology / Component | Purpose |
|---|---|---|
| **Actuators** | 5 kinematic joints (`J1–J5`) + Gripper (`J6`) | 6-DOF arm positioning & grasping |
| **PWM Driver** | PCA9685 (12-bit, 50 Hz, I2C `0x40`) | Smooth hardware PWM pulse generation (`500–2500 µs`) |
| **Microcontroller** | ESP32 (USB Serial @ `115200 baud`) | Deterministic serial-to-I2C servo bridge |
| **Vision Sensor** | Eye-in-Hand USB Camera (`cv2.CAP_DSHOW`) | Mounted on `J5` wrist assembly |
| **Workspace Calibration** | OpenCV ArUco (`DICT_4X4_50`, 50 mm) + Homography | Pixel `(u,v)` to table `(X,Y)` mm |
| **Object Detection** | Ultralytics YOLOv8 (`best.pt`) + OpenCV HSV | Color-agnostic shape detection + robust color sorting |
| **Motion Planning** | 4-Point IDW + DH FK + Numerical Jacobian | Compensates real-world servo sag & backlash |
| **Trajectory Smoothing** | Cosine S-curve (`0.5*(1 - cos(pi*t))`) | Eliminates abrupt starts/stops & servo jitter |

---

## Project Structure

```text
ROBOT_WORKING_SYSTEM/
├── main/
│   ├── joint_pick_interpolated.py   # Primary entry point: 5-stage pick & color-drop pipeline
│   ├── joint_pick.py                # Target finder & debug overlay utilities
│   ├── main.py                      # Camera capture, undistortion, YOLO+HSV block detection
│   ├── aruco_workspace.py           # 4-marker ArUco detection & IPPE-Square pose estimation
│   ├── perspective_transform.py     # Homography computation & orthographic workspace warp
│   ├── pixel_to_world.py            # Pixel-to-mm conversion & ray-plane cross-check
│   └── safety_checks.py             # Joint limits, workspace box, self-collision & IK gates
├── robot/
│   ├── robot_controller.py          # High-level arm & gripper orchestrator
│   ├── robot_kinematics.py          # Unified FK/IK interface
│   ├── forward_kinematics.py        # 5-DOF Denavit-Hartenberg (DH) forward kinematics
│   ├── inverse_kinematics.py        # Damped numerical IK solver
│   ├── serial_comms.py              # ESP32 serial protocol & cosine S-curve interpolation
│   ├── servo_config.py              # Calibrated PWM limits, home PWM, directions & PCA channels
│   ├── servo_mapping.py             # Angle <-> PWM conversion with clamping
│   └── gripper.py                   # J6 open/close controller
├── vision/
│   ├── block_detector.py            # YOLOv8 + HSV color profiles (Red/Green/Blue/Black)
│   └── camera_config.py             # Resolution, FPS, and FourCC settings
├── calibration/
│   └── camera_calibration.py        # Camera intrinsics & lens undistortion loader
├── data/
│   └── calibration/
│       └── camera_calibration.npz   # Measured camera matrix & distortion coefficients
├── models/
│   └── best.pt                      # Trained YOLOv8 block shape detector weights
├── docs/
│   └── project_masterclass.html     # Interactive HTML engineering & code guide
├── FUTURE_ROS2_PLAN.md              # Roadmap: Python -> ROS 2 + Gazebo + MoveIt 2
└── requirements.txt                 # Python dependencies
```

---

## Quick Start

> **Note on Module Imports:** The live runner resolves `industrial_eye_in_hand` from the workspace root (`Robotics_Camera_6dof/`). Run commands from the project root with your virtual environment activated.

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Offline Benchmark & Kinematics Validation (No Robot Required)
```bash
python -m industrial_eye_in_hand.joint_pick_interpolated --validate
```

### 3. Dry Run (Live Camera Detection Only — No Physical Motion)
```bash
python -m industrial_eye_in_hand.joint_pick_interpolated --camera 0
```

### 4. Live Autonomous Pick & Place (All Colors: Red, Green, Blue, Black)
```bash
python -m industrial_eye_in_hand.joint_pick_interpolated --camera 0 --execute --confirm INTERPOLATED_PICK
```

### 5. Pick a Specific Color Only
```bash
python -m industrial_eye_in_hand.joint_pick_interpolated --camera 0 --execute --confirm INTERPOLATED_PICK --color red
```

---

## Motion Sequence & Color Drop Zones

Every pick cycle executes at a uniform, smooth speed (`--motion-steps 50`, `--motion-step-delay-ms 30`):
1. **Approach**: Open gripper and hover above the target (`J3 +12°`, `J4 +12°`).
2. **Descend**: Vertical descent to the interpolated grasp pose (with `J1 -2°` trim, `J4 +6°` pickup trim, and local Jacobian right-side Z compensation for `X > 105 mm`).
3. **Grasp**: Close `J6` gripper (`1600 µs`).
4. **Coordinated Lift**: Lift `J2 +15°`, `J3 +30°`, `J4 +30°` **together**, followed by a **3-second** stabilization pause.
5. **Return & Color-Sorted Drop**: Return all joints together to `vision_home`, move to the color's designated drop pose, release, return to `vision_home`, and wait **3 seconds** before capturing the next frame.

| Color | Drop Joint Pose `[J1, J2, J3, J4, J5]` (deg) |
|---|---|
| **Red** | `[-72.0, 5.0, 0.0, -25.0, 0.0]` |
| **Green** | `[-60.0, -9.0, 10.0, -15.0, 0.0]` |
| **Blue** | `[-85.1, 8.0, 0.0, -35.0, 0.0]` |
| **Black** | `[-50.0, -25.0, 30.0, -5.0, 0.0]` |

---

## Future Roadmap: ROS 2, Gazebo & MoveIt 2

We have documented a complete multi-phase migration plan in [`FUTURE_ROS2_PLAN.md`](FUTURE_ROS2_PLAN.md) covering:
- **ROS 2 (Jazzy/Humble)** node architecture, `tf2` frames, and `ros2_control` ESP32 hardware interface
- **Gazebo** physics simulation with URDF/Xacro exported from CAD + simulated RGB-D camera
- **MoveIt 2** continuous, jerk-limited trajectories (TOTG / OMPL) replacing discrete Python steps
- **Perception Upgrades** including RGB-D depth sensing, oriented bounding boxes (6D pose), and closed-loop visual servoing
