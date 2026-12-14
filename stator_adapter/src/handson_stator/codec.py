"""Pure-Python codec, SE(3) conventions, rectification, and trajectory sampling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from stator.core.control import JointTrajectoryGoal, LinGoal, PtpGoal
from stator.core.embodiment import (
    PROTOCOL_REVISION,
    CommandCapability,
    EmbodimentSpec,
    JointSpec,
    MotionGroupSpec,
    RobotModel,
    SensorSpec,
    SoftwareProvenance,
    StationIdentity,
)
from stator.core.geometry import CameraIntrinsics, Pose3D, Stamp
from stator.core.se3 import matrix_to_pose, pose_to_matrix, validate_se3
from stator.server import (
    BackendGroupState,
    BackendObservation,
    PlannedMove,
    PlannedServo,
    PlannedServoTarget,
)

CONTROL_HZ: float = 30.0
EEF52_DIM: int = 52
HAND_DOF: int = 20
RIGHT_OFFSET: int = 0
LEFT_OFFSET: int = 26

DEFAULT_LINEAR_SPEED_MPS: float = 0.25
DEFAULT_ANGULAR_SPEED_RADPS: float = 1.0
DEFAULT_HAND_JOINT_SPEED_RADPS: float = 2.0

WORLD_FRAME: str = "world"
RIGHT_PALM_FRAME: str = "right_palm_link"
LEFT_PALM_FRAME: str = "left_palm_link"

OPENGL_TO_OPENCV: np.ndarray = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
OPENGL_TO_OPENCV.setflags(write=False)

DEFAULT_RIGHT_HAND_JOINTS: tuple[str, ...] = tuple(
    f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)
)
DEFAULT_LEFT_HAND_JOINTS: tuple[str, ...] = tuple(
    f"left_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)
)

ARM_CAPABILITIES: tuple[CommandCapability, ...] = (
    "move_ptp",
    "move_lin",
    "servo_pose",
    "servo_cartesian_chunk",
)
HAND_CAPABILITIES: tuple[CommandCapability, ...] = (
    "move_ptp",
    "move_trajectory",
    "servo_joint",
    "servo_joint_chunk",
)


@dataclass(frozen=True, slots=True)
class CameraGeometry:
    """Calibrated RGB (and optional co-registered depth) camera specification."""

    sensor_name: str
    role: str
    frame_id: str
    width: int
    height: int
    intrinsics: CameraIntrinsics


@dataclass(frozen=True, slots=True)
class Rectifier:
    """Precomputed OpenCV undistortion map pairing linear RGB and nearest Depth remaps."""

    map1: np.ndarray
    map2: np.ndarray
    rectified_intrinsics: CameraIntrinsics

    @classmethod
    def from_intrinsics(
        cls,
        intrinsics: CameraIntrinsics,
        *,
        width: int,
        height: int,
    ) -> Rectifier | None:
        if not intrinsics.distortion_coeffs or not any(
            abs(float(c)) > 1e-12 for c in intrinsics.distortion_coeffs
        ):
            return None
        import cv2

        k_mat = np.array(
            [
                [float(intrinsics.fx), 0.0, float(intrinsics.cx)],
                [0.0, float(intrinsics.fy), float(intrinsics.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        d_vec = np.asarray(intrinsics.distortion_coeffs, dtype=np.float64)
        new_k, _ = cv2.getOptimalNewCameraMatrix(
            k_mat, d_vec, (int(width), int(height)), alpha=0.0
        )
        map1, map2 = cv2.initUndistortRectifyMap(
            k_mat,
            d_vec,
            np.eye(3, dtype=np.float64),
            new_k,
            (int(width), int(height)),
            cv2.CV_32FC1,
        )
        rect_intr = CameraIntrinsics.from_matrix(
            new_k,
            distortion_model="",
            distortion_coeffs=(),
        )
        return cls(map1=map1, map2=map2, rectified_intrinsics=rect_intr)

    def remap_rgb(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        return np.ascontiguousarray(
            cv2.remap(
                rgb,
                self.map1,
                self.map2,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ),
            dtype=np.uint8,
        )

    def remap_depth(self, depth_m: np.ndarray) -> np.ndarray:
        import cv2

        return np.ascontiguousarray(
            cv2.remap(
                np.asarray(depth_m, dtype=np.float32),
                self.map1,
                self.map2,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=float("nan"),
            ),
            dtype=np.float32,
        )


def opengl_to_opencv_se3(t_world_cam_opengl: np.ndarray) -> np.ndarray:
    """Convert a HandsOn camera_to_world_opengl 4x4 SE(3) to OpenCV optical convention."""
    mat = validate_se3(t_world_cam_opengl, name="t_world_cam_opengl")
    return np.asarray(mat @ OPENGL_TO_OPENCV, dtype=np.float64)


def pose_from_xyz_rotvec(
    xyz: Sequence[float],
    rotvec: Sequence[float],
    *,
    frame_id: str = WORLD_FRAME,
) -> Pose3D:
    quat_xyzw = Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64)).as_quat()
    return Pose3D(
        frame_id=frame_id,
        x=float(xyz[0]),
        y=float(xyz[1]),
        z=float(xyz[2]),
        qx=float(quat_xyzw[0]),
        qy=float(quat_xyzw[1]),
        qz=float(quat_xyzw[2]),
        qw=float(quat_xyzw[3]),
    )


def pose_to_xyz_rotvec(pose: Pose3D) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.array([pose.x, pose.y, pose.z], dtype=np.float64)
    rot = Rotation.from_quat([pose.qx, pose.qy, pose.qz, pose.qw])
    rotvec = Rotation.from_matrix(rot.as_matrix()).as_rotvec()
    return xyz, rotvec


def pose_from_wxyz(
    pose_wxyz: Sequence[float], *, frame_id: str = WORLD_FRAME
) -> Pose3D:
    arr = np.asarray(pose_wxyz, dtype=np.float64)
    if arr.shape != (7,) or not np.isfinite(arr).all():
        raise ValueError(f"expected finite (7,) xyz+wxyz pose, got shape {arr.shape}")
    return Pose3D(
        frame_id=frame_id,
        x=float(arr[0]),
        y=float(arr[1]),
        z=float(arr[2]),
        qx=float(arr[4]),
        qy=float(arr[5]),
        qz=float(arr[6]),
        qw=float(arr[3]),
    )


def build_embodiment_spec(
    *,
    task: str,
    robot_id: str,
    right_hand_joints: Sequence[str] = DEFAULT_RIGHT_HAND_JOINTS,
    left_hand_joints: Sequence[str] = DEFAULT_LEFT_HAND_JOINTS,
    cameras: Sequence[CameraGeometry],
    include_depth: bool,
    robot_type: str = "handson_rokae_wuji",
) -> EmbodimentSpec:
    if len(right_hand_joints) != HAND_DOF or len(left_hand_joints) != HAND_DOF:
        raise ValueError(
            f"HandsOn hands require {HAND_DOF} joints each, got "
            f"{len(right_hand_joints)} and {len(left_hand_joints)}"
        )

    groups = (
        MotionGroupSpec(
            name="right_arm",
            joints=(),
            allowed_modes=("cartesian_eef",),
            base_frame=WORLD_FRAME,
            tip_frame=RIGHT_PALM_FRAME,
            supported_spaces=("cartesian",),
            capabilities=ARM_CAPABILITIES,
        ),
        MotionGroupSpec(
            name="left_arm",
            joints=(),
            allowed_modes=("cartesian_eef",),
            base_frame=WORLD_FRAME,
            tip_frame=LEFT_PALM_FRAME,
            supported_spaces=("cartesian",),
            capabilities=ARM_CAPABILITIES,
        ),
        MotionGroupSpec(
            name="right_hand",
            joints=tuple(JointSpec(name=j, unit="rad") for j in right_hand_joints),
            allowed_modes=("position",),
            supported_spaces=("joint",),
            capabilities=HAND_CAPABILITIES,
        ),
        MotionGroupSpec(
            name="left_hand",
            joints=tuple(JointSpec(name=j, unit="rad") for j in left_hand_joints),
            allowed_modes=("position",),
            supported_spaces=("joint",),
            capabilities=HAND_CAPABILITIES,
        ),
    )

    sensors: list[SensorSpec] = []
    for cam in cameras:
        sensors.append(
            SensorSpec(
                name=cam.sensor_name,
                kind="rgb",
                frame_id=cam.frame_id,
                width=cam.width,
                height=cam.height,
                encoding="rgb8",
                max_age_s=60.0,
                intrinsics=cam.intrinsics,
            )
        )
        if include_depth:
            sensors.append(
                SensorSpec(
                    name=f"{cam.sensor_name}_depth",
                    kind="depth",
                    frame_id=cam.frame_id,
                    width=cam.width,
                    height=cam.height,
                    encoding="32FC1",
                    max_age_s=60.0,
                    intrinsics=cam.intrinsics,
                )
            )

    return EmbodimentSpec(
        protocol_revision=PROTOCOL_REVISION,
        station=StationIdentity(
            robot_type=robot_type,
            robot_id=robot_id,
            cell=task,
        ),
        provenance=SoftwareProvenance(
            spec_version="v3",
            release_id="handson-stator-adapter-0.1.0",
            use_sim_time=True,
        ),
        model=RobotModel(groups=groups, sensors=tuple(sensors)),
    )


def eef52_to_observation(
    eef52: np.ndarray,
    *,
    right_hand_joints: Sequence[str] = DEFAULT_RIGHT_HAND_JOINTS,
    left_hand_joints: Sequence[str] = DEFAULT_LEFT_HAND_JOINTS,
    stamp: Stamp | None = None,
) -> BackendObservation:
    vec = np.asarray(eef52, dtype=np.float64)
    if vec.shape != (EEF52_DIM,) or not np.isfinite(vec).all():
        raise ValueError(f"expected finite (52,) EEF52 vector, got shape {vec.shape}")

    right_pose = pose_from_xyz_rotvec(vec[0:3], vec[3:6], frame_id=WORLD_FRAME)
    left_pose = pose_from_xyz_rotvec(vec[26:29], vec[29:32], frame_id=WORLD_FRAME)
    right_q = {name: float(vec[6 + idx]) for idx, name in enumerate(right_hand_joints)}
    left_q = {name: float(vec[32 + idx]) for idx, name in enumerate(left_hand_joints)}

    return BackendObservation(
        groups={
            "right_arm": BackendGroupState(
                positions={},
                control_mode="cartesian_eef",
                tcp_pose=right_pose,
                stamp=stamp,
            ),
            "left_arm": BackendGroupState(
                positions={},
                control_mode="cartesian_eef",
                tcp_pose=left_pose,
                stamp=stamp,
            ),
            "right_hand": BackendGroupState(
                positions=right_q,
                control_mode="position",
                stamp=stamp,
            ),
            "left_hand": BackendGroupState(
                positions=left_q,
                control_mode="position",
                stamp=stamp,
            ),
        }
    )


def _side_offset(group: str) -> int:
    if group.startswith("right_"):
        return RIGHT_OFFSET
    if group.startswith("left_"):
        return LEFT_OFFSET
    raise ValueError(f"unknown HandsOn group {group!r}")


def _rot_distance_rad(r0: Rotation, r1: Rotation) -> float:
    return float((r0.inv() * r1).magnitude())


def _interpolate_pose_tick(
    p0: np.ndarray,
    r0: Rotation,
    p1: np.ndarray,
    r1: Rotation,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    pos = (1.0 - alpha) * p0 + alpha * p1
    if _rot_distance_rad(r0, r1) < 1e-10:
        rot = r1
    else:
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
        rot = slerp(alpha)
    rotvec = Rotation.from_matrix(rot.as_matrix()).as_rotvec()
    return pos, rotvec


def _apply_hand_subset(
    base_hand: np.ndarray,
    joint_names: Sequence[str],
    target_joints: Sequence[str],
    target_positions: Sequence[float],
) -> np.ndarray:
    idx_map = {name: i for i, name in enumerate(joint_names)}
    out = base_hand.copy()
    for name, val in zip(target_joints, target_positions, strict=True):
        out[idx_map[name]] = float(val)
    return out


def _resample_joint_trajectory(
    base_hand: np.ndarray,
    joint_names: Sequence[str],
    goal: JointTrajectoryGoal,
    *,
    num_ticks: int,
    dt: float,
) -> list[np.ndarray]:
    times = np.array(
        [float(pt.time_from_start_s) for pt in goal.points], dtype=np.float64
    )
    waypoints = np.stack(
        [
            _apply_hand_subset(base_hand, joint_names, goal.joints, pt.positions)
            for pt in goal.points
        ],
        axis=0,
    )
    if times[0] > 0.0:
        times = np.concatenate([[0.0], times])
        waypoints = np.concatenate([base_hand[None, :], waypoints], axis=0)
    total_t = max(float(times[-1]), dt)
    out: list[np.ndarray] = []
    for k in range(1, num_ticks + 1):
        t = min(k * dt, total_t)
        hi = int(np.searchsorted(times, t, side="left"))
        if hi <= 0:
            out.append(waypoints[0].copy())
        elif hi >= len(times):
            out.append(waypoints[-1].copy())
        else:
            t0, t1 = float(times[hi - 1]), float(times[hi])
            w = 1.0 if t1 <= t0 else (t - t0) / (t1 - t0)
            out.append(((1.0 - w) * waypoints[hi - 1] + w * waypoints[hi]).copy())
    return out


def plan_move_to_eef52_ticks(
    planned: PlannedMove,
    current_target: np.ndarray,
    *,
    right_hand_joints: Sequence[str] = DEFAULT_RIGHT_HAND_JOINTS,
    left_hand_joints: Sequence[str] = DEFAULT_LEFT_HAND_JOINTS,
    control_hz: float = CONTROL_HZ,
) -> list[np.ndarray]:
    """Expand a validated PlannedMove into sequential 30 Hz EEF52 command vectors."""
    cursor = np.asarray(current_target, dtype=np.float64).copy()
    if cursor.shape != (EEF52_DIM,) or not np.isfinite(cursor).all():
        raise ValueError(f"expected finite (52,) current_target, got {cursor.shape}")
    dt = 1.0 / float(control_hz)
    hand_names = {"right_hand": right_hand_joints, "left_hand": left_hand_joints}
    all_ticks: list[np.ndarray] = []

    for segment in planned.segments:
        vel_scale = (
            float(segment.velocity_scale) if segment.velocity_scale is not None else 1.0
        )
        arm_targets: dict[str, tuple[np.ndarray, Rotation]] = {}
        hand_targets: dict[str, np.ndarray] = {}
        hand_trajs: dict[str, JointTrajectoryGoal] = {}
        inferred_dur = 0.0

        for goal in segment.goals:
            prim = goal.primitive
            if goal.group in ("right_arm", "left_arm"):
                if isinstance(prim, (PtpGoal, LinGoal)):
                    pose = prim.pose
                    if pose is None:
                        raise ValueError(f"{goal.group} requires a Cartesian pose goal")
                else:
                    raise ValueError(
                        f"{goal.group} does not support {type(prim).__name__}"
                    )
                off = _side_offset(goal.group)
                p0 = cursor[off : off + 3]
                r0 = Rotation.from_rotvec(cursor[off + 3 : off + 6])
                p1, rv1 = pose_to_xyz_rotvec(pose)
                r1 = Rotation.from_rotvec(rv1)
                arm_targets[goal.group] = (p1, r1)
                lin_t = float(np.linalg.norm(p1 - p0)) / (
                    DEFAULT_LINEAR_SPEED_MPS * vel_scale
                )
                ang_t = _rot_distance_rad(r0, r1) / (
                    DEFAULT_ANGULAR_SPEED_RADPS * vel_scale
                )
                inferred_dur = max(inferred_dur, lin_t, ang_t)
            elif goal.group in ("right_hand", "left_hand"):
                off = _side_offset(goal.group)
                q0 = cursor[off + 6 : off + 26]
                if isinstance(prim, PtpGoal):
                    if prim.joints is None:
                        raise ValueError(f"{goal.group} requires a joint goal")
                    q1 = _apply_hand_subset(
                        q0,
                        hand_names[goal.group],
                        prim.joints.joints,
                        prim.joints.positions,
                    )
                    hand_targets[goal.group] = q1
                    j_t = float(np.max(np.abs(q1 - q0))) / (
                        DEFAULT_HAND_JOINT_SPEED_RADPS * vel_scale
                    )
                    inferred_dur = max(inferred_dur, j_t)
                elif isinstance(prim, JointTrajectoryGoal):
                    hand_trajs[goal.group] = prim
                    inferred_dur = max(
                        inferred_dur, float(prim.points[-1].time_from_start_s)
                    )
                else:
                    raise ValueError(
                        f"{goal.group} does not support {type(prim).__name__}"
                    )
            else:
                raise ValueError(f"unknown motion group {goal.group!r}")

        seg_dur = (
            float(segment.duration_s)
            if segment.duration_s is not None
            else inferred_dur
        )
        num_ticks = max(1, int(math.ceil(seg_dur * control_hz - 1e-9)))

        start_arms = {
            g: (
                cursor[_side_offset(g) : _side_offset(g) + 3].copy(),
                Rotation.from_rotvec(cursor[_side_offset(g) + 3 : _side_offset(g) + 6]),
            )
            for g in arm_targets
        }
        start_hands = {
            g: cursor[_side_offset(g) + 6 : _side_offset(g) + 26].copy()
            for g in hand_targets
        }
        sampled_trajs = {
            g: _resample_joint_trajectory(
                cursor[_side_offset(g) + 6 : _side_offset(g) + 26],
                hand_names[g],
                traj,
                num_ticks=num_ticks,
                dt=dt,
            )
            for g, traj in hand_trajs.items()
        }

        for tick_idx in range(1, num_ticks + 1):
            alpha = tick_idx / num_ticks
            step_vec = cursor.copy()
            for g, (p1, r1) in arm_targets.items():
                off = _side_offset(g)
                p0, r0 = start_arms[g]
                pos, rv = _interpolate_pose_tick(p0, r0, p1, r1, alpha)
                step_vec[off : off + 3] = pos
                step_vec[off + 3 : off + 6] = rv
            for g, q1 in hand_targets.items():
                off = _side_offset(g)
                q0 = start_hands[g]
                step_vec[off + 6 : off + 26] = (1.0 - alpha) * q0 + alpha * q1
            for g, seq in sampled_trajs.items():
                off = _side_offset(g)
                step_vec[off + 6 : off + 26] = seq[tick_idx - 1]
            all_ticks.append(step_vec.astype(np.float32))
            cursor = step_vec

    return all_ticks


def _clamp_pose_step(
    p0: np.ndarray,
    r0: Rotation,
    p1: np.ndarray,
    r1: Rotation,
    max_lin: float | None,
    max_ang: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    dp = p1 - p0
    dist = float(np.linalg.norm(dp))
    pos = (
        p1
        if (max_lin is None or dist <= max_lin or dist == 0.0)
        else p0 + dp * (max_lin / dist)
    )

    ang = _rot_distance_rad(r0, r1)
    if max_ang is None or ang <= max_ang or ang < 1e-10:
        rot = r1
    else:
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
        rot = slerp(max_ang / ang)
    return pos, Rotation.from_matrix(rot.as_matrix()).as_rotvec()


def _apply_servo_target(
    vec: np.ndarray,
    target: PlannedServoTarget,
    hand_names: Mapping[str, Sequence[str]],
) -> None:
    off = _side_offset(target.group)
    if target.group in ("right_arm", "left_arm"):
        if target.pose is None:
            raise ValueError(f"{target.group} servo requires a pose target")
        p0 = vec[off : off + 3]
        r0 = Rotation.from_rotvec(vec[off + 3 : off + 6])
        p1, rv1 = pose_to_xyz_rotvec(target.pose)
        r1 = Rotation.from_rotvec(rv1)
        pos, rv = _clamp_pose_step(
            p0, r0, p1, r1, target.max_linear_step_m, target.max_angular_step_rad
        )
        vec[off : off + 3] = pos
        vec[off + 3 : off + 6] = rv
    elif target.group in ("right_hand", "left_hand"):
        if target.joints is None:
            raise ValueError(f"{target.group} servo requires a joints target")
        q0 = vec[off + 6 : off + 26]
        q1 = _apply_hand_subset(
            q0, hand_names[target.group], target.joints.joints, target.joints.positions
        )
        if target.max_joint_step_rad is not None:
            dq = np.clip(q1 - q0, -target.max_joint_step_rad, target.max_joint_step_rad)
            q1 = q0 + dq
        vec[off + 6 : off + 26] = q1
    else:
        raise ValueError(f"unknown servo group {target.group!r}")


def plan_servo_to_eef52_ticks(
    planned: PlannedServo,
    current_target: np.ndarray,
    *,
    right_hand_joints: Sequence[str] = DEFAULT_RIGHT_HAND_JOINTS,
    left_hand_joints: Sequence[str] = DEFAULT_LEFT_HAND_JOINTS,
    control_hz: float = CONTROL_HZ,
) -> list[np.ndarray]:
    """Expand a validated PlannedServo setpoint or chunk into 30 Hz EEF52 commands."""
    cursor = np.asarray(current_target, dtype=np.float64).copy()
    if cursor.shape != (EEF52_DIM,) or not np.isfinite(cursor).all():
        raise ValueError(f"expected finite (52,) current_target, got {cursor.shape}")
    hand_names = {"right_hand": right_hand_joints, "left_hand": left_hand_joints}

    if planned.setpoint is not None:
        step_vec = cursor.copy()
        for target in planned.setpoint.targets:
            _apply_servo_target(step_vec, target, hand_names)
        return [step_vec.astype(np.float32)]

    if planned.chunk is None:
        return []

    chunk = planned.chunk
    max_t = 0.0
    for ct in chunk.cartesian_tracks:
        if ct.points:
            max_t = max(max_t, float(ct.points[-1].time_from_start_s))
    for jt in chunk.joint_tracks:
        if jt.points:
            max_t = max(max_t, float(jt.points[-1].time_from_start_s))
    max_pts = max(
        [len(ct.points) for ct in chunk.cartesian_tracks]
        + [len(jt.points) for jt in chunk.joint_tracks]
        + [0]
    )
    if max_pts == 0:
        return []

    dt = 1.0 / float(control_hz)
    num_ticks = (
        max(1, int(math.ceil(max_t * control_hz - 1e-9))) if max_t > 0.0 else max_pts
    )

    ticks: list[np.ndarray] = []
    for tick_idx in range(1, num_ticks + 1):
        t = tick_idx * dt
        step_vec = cursor.copy()
        for ct in chunk.cartesian_tracks:
            off = _side_offset(ct.group)
            pts = ct.points
            if not pts:
                continue
            p0 = cursor[off : off + 3]
            r0 = Rotation.from_rotvec(cursor[off + 3 : off + 6])
            times = [float(p.time_from_start_s) for p in pts]
            if max_t <= 0.0:
                chosen = pts[min(tick_idx - 1, len(pts) - 1)]
                p1, rv1 = pose_to_xyz_rotvec(chosen.pose)
            else:
                hi = int(np.searchsorted(times, t, side="left"))
                if hi <= 0:
                    p1, rv1 = pose_to_xyz_rotvec(pts[0].pose)
                elif hi >= len(pts):
                    p1, rv1 = pose_to_xyz_rotvec(pts[-1].pose)
                else:
                    pa, rva = pose_to_xyz_rotvec(pts[hi - 1].pose)
                    pb, rvb = pose_to_xyz_rotvec(pts[hi].pose)
                    w = (
                        1.0
                        if times[hi] <= times[hi - 1]
                        else (t - times[hi - 1]) / (times[hi] - times[hi - 1])
                    )
                    p1, rv1 = _interpolate_pose_tick(
                        pa, Rotation.from_rotvec(rva), pb, Rotation.from_rotvec(rvb), w
                    )
            r1 = Rotation.from_rotvec(rv1)
            pos, rv = _clamp_pose_step(
                p0, r0, p1, r1, ct.max_linear_step_m, ct.max_angular_step_rad
            )
            step_vec[off : off + 3] = pos
            step_vec[off + 3 : off + 6] = rv

        for jt in chunk.joint_tracks:
            off = _side_offset(jt.group)
            pts = jt.points
            if not pts:
                continue
            q0 = cursor[off + 6 : off + 26]
            if max_t <= 0.0:
                chosen_pt = pts[min(tick_idx - 1, len(pts) - 1)]
                q1 = _apply_hand_subset(
                    q0, hand_names[jt.group], jt.joints, chosen_pt.positions
                )
            else:
                times = [float(p.time_from_start_s) for p in pts]
                hi = int(np.searchsorted(times, t, side="left"))
                if hi <= 0:
                    q1 = _apply_hand_subset(
                        q0, hand_names[jt.group], jt.joints, pts[0].positions
                    )
                elif hi >= len(pts):
                    q1 = _apply_hand_subset(
                        q0, hand_names[jt.group], jt.joints, pts[-1].positions
                    )
                else:
                    qa = _apply_hand_subset(
                        q0, hand_names[jt.group], jt.joints, pts[hi - 1].positions
                    )
                    qb = _apply_hand_subset(
                        q0, hand_names[jt.group], jt.joints, pts[hi].positions
                    )
                    w = (
                        1.0
                        if times[hi] <= times[hi - 1]
                        else (t - times[hi - 1]) / (times[hi] - times[hi - 1])
                    )
                    q1 = (1.0 - w) * qa + w * qb
            if jt.max_step_delta is not None:
                q1 = q0 + np.clip(q1 - q0, -jt.max_step_delta, jt.max_step_delta)
            step_vec[off + 6 : off + 26] = q1

        ticks.append(step_vec.astype(np.float32))
        cursor = step_vec

    return ticks


def tf_pose_to_tool_dict(pose: Pose3D) -> dict[str, Any]:
    return {
        "frame_id": pose.frame_id,
        "x": pose.x,
        "y": pose.y,
        "z": pose.z,
        "qx": pose.qx,
        "qy": pose.qy,
        "qz": pose.qz,
        "qw": pose.qw,
    }


def resolve_relative_tf(
    world_poses: Mapping[str, np.ndarray],
    target_frame: str,
    source_frame: str,
) -> Pose3D:
    """Compute T_target_source from a frame->T_world_frame map."""
    if target_frame == source_frame:
        return Pose3D(
            frame_id=target_frame, x=0.0, y=0.0, z=0.0, qx=0.0, qy=0.0, qz=0.0, qw=1.0
        )
    if target_frame not in world_poses:
        raise KeyError(f"unknown target_frame {target_frame!r}")
    if source_frame not in world_poses:
        raise KeyError(f"unknown source_frame {source_frame!r}")
    t_world_target = world_poses[target_frame]
    t_world_source = world_poses[source_frame]
    t_target_source = np.linalg.inv(t_world_target) @ t_world_source
    return matrix_to_pose(t_target_source, frame_id=target_frame)


def pose_to_world_matrix(pose: Pose3D) -> np.ndarray:
    return pose_to_matrix(pose)
