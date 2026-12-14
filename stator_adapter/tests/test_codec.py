"""Unit tests for pure HandsOn <-> Stator codec, TF flips, rectification, and interpolation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from stator.core.control import (
    CartesianPoint,
    ChunkPoint,
    JointTrajectoryGoal,
    JointVector,
    LinGoal,
    PtpGoal,
)
from stator.core.geometry import CameraIntrinsics, Pose3D
from stator.server import (
    PlannedGroupMove,
    PlannedMove,
    PlannedMoveSegment,
    PlannedServo,
    PlannedServoChunk,
    PlannedServoSetpoint,
    PlannedServoTarget,
    ResolvedCartesianTrack,
    ResolvedJointTrack,
)

from handson_stator.codec import (
    DEFAULT_LEFT_HAND_JOINTS,
    DEFAULT_RIGHT_HAND_JOINTS,
    EEF52_DIM,
    Rectifier,
    eef52_to_observation,
    opengl_to_opencv_se3,
    plan_move_to_eef52_ticks,
    plan_servo_to_eef52_ticks,
    pose_from_xyz_rotvec,
)
from fake_env import make_look_at_opengl


def test_opengl_to_opencv_unprojection_round_trip() -> None:
    t_world_cam_gl = make_look_at_opengl(
        eye=np.array([-0.675, 0.0, 1.5885]),
        target=np.array([-0.15, 0.0, 1.0]),
    )
    t_world_cam_cv = opengl_to_opencv_se3(t_world_cam_gl)
    p_world = np.array([0.05, -0.08, 0.92], dtype=np.float64)
    p_cam_cv = (np.linalg.inv(t_world_cam_cv) @ np.append(p_world, 1.0))[:3]
    assert p_cam_cv[2] > 0.0

    k = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    u = k.fx * (p_cam_cv[0] / p_cam_cv[2]) + k.cx
    v = k.fy * (p_cam_cv[1] / p_cam_cv[2]) + k.cy

    ray_cam = np.array(
        [
            (u - k.cx) * p_cam_cv[2] / k.fx,
            (v - k.cy) * p_cam_cv[2] / k.fy,
            p_cam_cv[2],
            1.0,
        ]
    )
    lifted = (t_world_cam_cv @ ray_cam)[:3]
    assert np.allclose(lifted, p_world, atol=1e-6)


def test_rectifier_preserves_depth_values_without_blending_nan() -> None:
    cv2 = pytest.importorskip("cv2")
    del cv2
    intr = CameraIntrinsics(
        fx=460.0,
        fy=460.0,
        cx=427.0,
        cy=240.0,
        distortion_model="plumb_bob",
        distortion_coeffs=(0.00365, -0.0413, 0.00017, 0.00002, 0.0291),
    )
    rect = Rectifier.from_intrinsics(intr, width=854, height=480)
    assert rect is not None
    assert rect.rectified_intrinsics.distortion_coeffs == ()

    rgb = np.full((480, 854, 3), 120, dtype=np.uint8)
    depth = np.full((480, 854), 1.25, dtype=np.float32)
    depth[:20, :20] = np.nan

    rgb_out = rect.remap_rgb(rgb)
    depth_out = rect.remap_depth(depth)
    assert rgb_out.shape == (480, 854, 3) and rgb_out.dtype == np.uint8
    assert depth_out.shape == (480, 854) and depth_out.dtype == np.float32
    assert float(depth_out[240, 427]) == pytest.approx(1.25, abs=1e-6)


def test_eef52_observation_round_trip() -> None:
    vec = np.zeros(EEF52_DIM, dtype=np.float32)
    vec[0:3] = [0.1, -0.2, 0.9]
    vec[3:6] = Rotation.from_euler("xyz", [0.2, -0.3, 0.4]).as_rotvec()
    vec[6:26] = np.linspace(0.0, 0.5, 20)
    vec[26:29] = [0.2, 0.3, 1.1]
    vec[32:52] = np.linspace(0.5, 0.0, 20)

    obs = eef52_to_observation(vec)
    assert obs.groups["right_arm"].tcp_pose is not None
    assert obs.groups["right_arm"].tcp_pose.x == pytest.approx(0.1, abs=1e-6)
    assert obs.groups["left_arm"].tcp_pose is not None
    assert obs.groups["left_arm"].tcp_pose.y == pytest.approx(0.3, abs=1e-6)
    assert len(obs.groups["right_hand"].positions) == 20
    assert obs.groups["right_hand"].positions[
        DEFAULT_RIGHT_HAND_JOINTS[-1]
    ] == pytest.approx(0.5, abs=1e-6)
    assert obs.groups["left_hand"].positions[
        DEFAULT_LEFT_HAND_JOINTS[0]
    ] == pytest.approx(0.5, abs=1e-6)


def test_plan_move_interpolates_right_arm_and_holds_other_groups() -> None:
    cur = np.zeros(EEF52_DIM, dtype=np.float32)
    cur[0:3] = [0.0, 0.0, 1.0]
    cur[26:29] = [0.1, 0.2, 1.1]
    cur[6:26] = 0.25
    cur[32:52] = 0.75

    target_pose = pose_from_xyz_rotvec([0.3, 0.0, 1.0], [0.0, 0.0, np.pi / 2.0])
    planned = PlannedMove(
        segments=(
            PlannedMoveSegment(
                goals=(
                    PlannedGroupMove(
                        group="right_arm", primitive=LinGoal(pose=target_pose)
                    ),
                ),
                duration_s=0.5,
            ),
        ),
        groups=("right_arm",),
    )

    ticks = plan_move_to_eef52_ticks(planned, cur, control_hz=30.0)
    assert len(ticks) == 15
    assert np.allclose(ticks[-1][0:3], [0.3, 0.0, 1.0], atol=1e-5)
    assert np.allclose(ticks[7][0:3], [0.3 * 8 / 15, 0.0, 1.0], atol=1e-5)
    for tick in ticks:
        assert np.allclose(tick[26:29], [0.1, 0.2, 1.1], atol=1e-6)
        assert np.allclose(tick[6:26], 0.25, atol=1e-6)
        assert np.allclose(tick[32:52], 0.75, atol=1e-6)


def test_plan_move_hand_trajectory_and_servo_clamping() -> None:
    cur = np.zeros(EEF52_DIM, dtype=np.float32)
    traj = JointTrajectoryGoal(
        joints=(DEFAULT_RIGHT_HAND_JOINTS[0], DEFAULT_RIGHT_HAND_JOINTS[1]),
        points=(
            ChunkPoint(time_from_start_s=0.1, positions=(0.2, 0.4)),
            ChunkPoint(time_from_start_s=0.2, positions=(0.6, 0.8)),
        ),
    )
    planned = PlannedMove(
        segments=(
            PlannedMoveSegment(
                goals=(PlannedGroupMove(group="right_hand", primitive=traj),),
            ),
        ),
        groups=("right_hand",),
    )
    ticks = plan_move_to_eef52_ticks(planned, cur, control_hz=30.0)
    assert len(ticks) == 6
    assert ticks[-1][6] == pytest.approx(0.6, abs=1e-5)
    assert ticks[-1][7] == pytest.approx(0.8, abs=1e-5)

    servo = PlannedServo(
        setpoint=PlannedServoSetpoint(
            targets=(
                PlannedServoTarget(
                    group="right_arm",
                    pose=Pose3D("world", 1.0, 0.0, 0.0),
                    max_linear_step_m=0.05,
                ),
                PlannedServoTarget(
                    group="left_hand",
                    joints=JointVector(
                        joints=(DEFAULT_LEFT_HAND_JOINTS[0],),
                        positions=(0.9,),
                    ),
                    max_joint_step_rad=0.1,
                ),
            )
        ),
        groups=("right_arm", "left_hand"),
    )
    servo_ticks = plan_servo_to_eef52_ticks(servo, cur)
    assert len(servo_ticks) == 1
    assert servo_ticks[0][0] == pytest.approx(0.05, abs=1e-6)
    assert servo_ticks[0][32] == pytest.approx(0.1, abs=1e-6)

    chunk = PlannedServo(
        chunk=PlannedServoChunk(
            cartesian_tracks=(
                ResolvedCartesianTrack(
                    group="right_arm",
                    frame_id="world",
                    points=(
                        CartesianPoint(
                            time_from_start_s=1.0 / 30.0,
                            pose=Pose3D("world", 0.02, 0.0, 0.0),
                        ),
                        CartesianPoint(
                            time_from_start_s=2.0 / 30.0,
                            pose=Pose3D("world", 0.04, 0.0, 0.0),
                        ),
                    ),
                ),
            ),
            joint_tracks=(
                ResolvedJointTrack(
                    group="right_hand",
                    joints=(DEFAULT_RIGHT_HAND_JOINTS[0],),
                    units=("rad",),
                    points=(
                        ChunkPoint(time_from_start_s=1.0 / 30.0, positions=(0.1,)),
                        ChunkPoint(time_from_start_s=2.0 / 30.0, positions=(0.2,)),
                    ),
                ),
            ),
        ),
        groups=("right_arm", "right_hand"),
    )
    chunk_ticks = plan_servo_to_eef52_ticks(chunk, cur)
    assert len(chunk_ticks) == 2
    assert chunk_ticks[-1][0] == pytest.approx(0.04, abs=1e-6)
    assert chunk_ticks[-1][6] == pytest.approx(0.2, abs=1e-6)
