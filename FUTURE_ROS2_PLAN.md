# Future Engineering Plan: Migrating from Python to ROS 2, Gazebo & MoveIt 2

This roadmap outlines how to evolve our working Python 6-DOF eye-in-hand pick-and-place system into a production-grade **ROS 2** robotics stack with **Gazebo** simulation, **MoveIt 2** fluid motion planning, and upgraded **camera perception**.

---

## Why Migrate Beyond the Current Python Script?

Our current Python architecture (`joint_pick_interpolated.py`) works reliably on the physical workspace, but it has structural ceilings:
1. **Single-Process Blocking Loop:** Camera capture, YOLO inference, planning, and serial I/O run sequentially in one Python process.
2. **Discrete Point-to-Point S-Curve:** `move_smooth()` sends 50 discrete steps over Python `time.sleep()`, which lacks true velocity/acceleration continuity across multi-segment paths (e.g., Approach $\rightarrow$ Descend without stopping).
3. **No 3D Collision Environment:** Safety checks verify static joint limits and link distances, but cannot plan around dynamic obstacles on the table.
4. **2D Planar Homography Assumption:** ArUco homography assumes all blocks sit on $Z = 0$ and does not measure block rotation ($\theta$) for wrist alignment (`J5`).

---

## Phase 1: ROS 2 Node Architecture (Weeks 1–2)

**Target Distro:** ROS 2 Jazzy (Ubuntu 24.04) or ROS 2 Humble (Ubuntu 22.04).

Split the monolith into decoupled ROS 2 packages communicating over DDS topics, services, and actions:

| Package / Node | Responsibility | Key Interfaces |
|---|---|---|
| `arm_description` | URDF/Xacro model generated from CAD + DH parameters (`J1–J5`, `J6` gripper, `camera_link`) | `/robot_description`, `robot_state_publisher`, `tf2` |
| `arm_hardware` | `ros2_control` `SystemInterface` (C++ or Python) talking to ESP32 over Serial or **micro-ROS** | `JointStateBroadcaster`, `JointTrajectoryController` |
| `arm_vision` | Camera driver + undistortion + ArUco `tf2` broadcaster + YOLOv8/HSV node | `/camera/image_raw`, `/detected_blocks`, `tf2` (`camera_link -> workspace_frame`) |
| `arm_planner` | Executive state machine (BehaviorTree.CPP or SMACH/PyTrees) | MoveIt 2 `MoveGroup` action client + Gripper service |

### Key Win: `tf2` Transform Tree
Instead of manually multiplying homographies and DH matrices in Python scripts, `tf2` automatically maintains:
```text
base_link -> link1 -> link2 -> link3 -> link4 -> link5 (wrist) -> camera_link -> workspace_aruco_frame
```
At any instant, any node can query the exact 3D pose of a block in `base_link` coordinates.

---

## Phase 2: URDF + Gazebo Simulation (Weeks 3–4)

**Goal:** Test every motion, collision boundary, and camera algorithm in a physics simulator before risking real servos.

1. **Export CAD to URDF/Xacro:**
   - Export STL/DAE meshes for the base and links `J1–J5` + gripper fingers.
   - Add accurate `<inertial>` mass/inertia tensors (critical so Gazebo physics reflects real `J2` gravity torque!).
   - Encode exact joint limits from `servo_config.py`.
2. **Add `gz_ros2_control` & Simulated Camera:**
   - Attach a Gazebo camera sensor plugin to `camera_link` with matching FOV and resolution (`camera_calibration.npz`).
   - Spawn virtual 50 mm ArUco markers and colored cubes (`red`, `green`, `blue`, `black`) on a Gazebo table.
3. **Sim-to-Real Parity:**
   - Run the exact same `arm_vision` and `arm_planner` nodes against Gazebo first, then swap only `arm_hardware` to run on the physical ESP32!

---

## Phase 3: MoveIt 2 for Fluid, Jerk-Limited Motion (Weeks 5–6)

**Goal:** Replace discrete 50-step stops between stages with **fluid, continuous, collision-free trajectories**.

1. **MoveIt Setup Assistant:**
   - Define planning group `arm` (`J1–J5`) and end-effector `gripper` (`J6`).
   - Generate the Self-Collision Matrix (SRDF) automatically.
2. **Smooth Continuous Trajectories:**
   - Use **OMPL** (for obstacle-avoiding transfers to drop bins) and **Pilz Industrial Motion Planner** (`LIN` / `PTP` blending) for straight vertical descent onto blocks.
   - Enable **Time-Optimal Trajectory Generation (TOTG)** or Ruckig jerk-limiting so velocity and acceleration are continuous across waypoints — eliminating the 1-second stops and mechanical wobble.
   - Stream `JointTrajectory` points to `JointTrajectoryController` at **50–100 Hz**, with the ESP32 executing smooth micro-interpolation between frames.
3. **MoveIt Planning Scene:**
   - Add the table plane and color drop bins as permanent collision objects so the arm never clips the table or bin walls.

---

## Phase 4: Enhancing the Camera & Perception (Weeks 7–8)

**Goal:** Faster, 3D-aware, closed-loop vision that handles rotated blocks, varying lighting, and grasp verification.

1. **Hardware Camera Upgrade:**
   - Upgrade from a standard rolling-shutter USB webcam to a **global-shutter USB camera** (eliminates motion blur) or an **RGB-D depth camera** (e.g., Intel RealSense D435i or Luxonis OAK-D) mounted on `J5` or overhead.
2. **6D Pose & Block Orientation (`J5` Alignment):**
   - Replace axis-aligned YOLO bounding boxes with **YOLOv8-OBB (Oriented Bounding Boxes)** or **OpenCV `minAreaRect`** inside the mask so we know the block's yaw angle $\theta$.
   - Command `J5` (wrist roll) to rotate to $\theta$ before descending so the gripper jaws always align squarely with the block faces.
3. **Post-Lift Grasp Verification:**
   - After the coordinated `J2+J3+J4` lift, use the camera (or a gripper IR/force sensor) to confirm the block is no longer on the table and is held between the jaws before moving to the drop zone.
4. **Closed-Loop Visual Servoing (IBVS):**
   - Instead of open-loop blind descent from `vision_home`, perform 1–2 quick visual servoing micro-adjustments mid-approach as the camera gets closer to the block, cutting residual error from ~5 mm down to < 1 mm.
5. **Upgraded Calibration:**
   - Replace single-checkerboard calibration with a **ChArUco board** for sub-pixel intrinsics and automated **MoveIt Hand-Eye Calibration** (`easy_handeye2`).
