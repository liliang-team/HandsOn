"""In-memory HandsOn EEF52PolicyWrapper test double with real 3D camera geometry."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from stator.core.geometry import CameraIntrinsics

from handson_stator.codec import EEF52_DIM, OPENGL_TO_OPENCV, CameraGeometry


def make_look_at_opengl(
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray | None = None,
) -> np.ndarray:
    """Build camera_to_world_opengl (+X right, +Y up, -Z forward)."""
    up_vec = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if up is None
        else np.asarray(up, dtype=np.float64)
    )
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    z_axis = -forward / np.linalg.norm(forward)
    x_axis = np.cross(up_vec, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = x_axis
    mat[:3, 1] = y_axis
    mat[:3, 2] = z_axis
    mat[:3, 3] = np.asarray(eye, dtype=np.float64)
    return mat


class FakeHandsOnEnv:
    """Faithful EEF52PolicyWrapper test double enforcing single-thread access."""

    def __init__(
        self,
        *,
        owner_thread_id: int | None = None,
        target_world_xyz: tuple[float, float, float] = (0.05, -0.04, 0.88),
        front_distortion: tuple[float, ...] = (),
        width: int = 160,
        height: int = 120,
        step_delay_s: float = 0.0,
    ) -> None:
        self.owner_thread_id = owner_thread_id
        self.target_world_xyz = np.asarray(target_world_xyz, dtype=np.float64)
        self.width = int(width)
        self.height = int(height)
        self.step_delay_s = float(step_delay_s)

        self._control_dt = 1.0 / 30.0
        self._time_limit = 10.0
        self.env_step = 0
        self.task_overlay_prompt = "Pick the red ball and place it into the bowl."
        self.native = self

        self._front_pose_opengl = make_look_at_opengl(
            eye=np.array([-0.675, 0.0, 1.5885]),
            target=np.array([-0.15, 0.0, 1.0]),
        )
        self._wrist_left_pose_opengl = make_look_at_opengl(
            eye=np.array([-0.3, 0.25, 1.25]),
            target=np.array([0.0, 0.0, 0.9]),
        )
        self._wrist_right_pose_opengl = make_look_at_opengl(
            eye=np.array([-0.3, -0.25, 1.25]),
            target=np.array([0.0, 0.0, 0.9]),
        )

        fx = float(width) * 0.9
        fy = float(width) * 0.9
        cx = float(width) / 2.0
        cy = float(height) / 2.0
        dist_model = "plumb_bob" if front_distortion else ""
        self.camera_geometries = (
            CameraGeometry(
                sensor_name="front",
                role="main",
                frame_id="front_optical_frame",
                width=self.width,
                height=self.height,
                intrinsics=CameraIntrinsics(
                    fx=fx,
                    fy=fy,
                    cx=cx,
                    cy=cy,
                    distortion_model=dist_model,
                    distortion_coeffs=front_distortion,
                ),
            ),
            CameraGeometry(
                sensor_name="wrist_left",
                role="wrist_left",
                frame_id="wrist_left_optical_frame",
                width=self.width,
                height=self.height,
                intrinsics=CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy),
            ),
            CameraGeometry(
                sensor_name="wrist_right",
                role="wrist_right",
                frame_id="wrist_right_optical_frame",
                width=self.width,
                height=self.height,
                intrinsics=CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy),
            ),
        )

        self.state = self._initial_state()
        self.actions_received: list[np.ndarray] = []
        self.reset_seeds: list[int | None] = []
        self.closed = False

    def _assert_owner_thread(self) -> None:
        if (
            self.owner_thread_id is not None
            and threading.get_ident() != self.owner_thread_id
        ):
            raise AssertionError(
                f"FakeHandsOnEnv accessed off owner thread: "
                f"got {threading.get_ident()}, expected {self.owner_thread_id}"
            )

    @staticmethod
    def _initial_state() -> np.ndarray:
        vec = np.zeros(EEF52_DIM, dtype=np.float32)
        vec[0:3] = [0.15, -0.25, 1.05]
        vec[3:6] = Rotation.from_euler("xyz", [0.0, 0.0, 0.0]).as_rotvec()
        vec[26:29] = [0.15, 0.25, 1.05]
        vec[29:32] = Rotation.from_euler("xyz", [0.0, 0.0, 0.0]).as_rotvec()
        return vec

    def camera_world_poses_opengl(self) -> dict[str, np.ndarray]:
        self._assert_owner_thread()
        return {
            "front": self._front_pose_opengl.copy(),
            "wrist_left": self._wrist_left_pose_opengl.copy(),
            "wrist_right": self._wrist_right_pose_opengl.copy(),
        }

    def project_world_point_to_front(
        self, point_world: np.ndarray
    ) -> tuple[float, float, float]:
        """Project a world 3D point into the raw (possibly distorted) front camera pixel."""
        t_world_cam_cv = self._front_pose_opengl @ OPENGL_TO_OPENCV
        t_cam_world = np.linalg.inv(t_world_cam_cv)
        p_cam = (
            t_cam_world @ np.append(np.asarray(point_world, dtype=np.float64), 1.0)
        )[:3]
        x = p_cam[0] / p_cam[2]
        y = p_cam[1] / p_cam[2]
        intr = self.camera_geometries[0].intrinsics
        if intr.distortion_coeffs:
            d = list(intr.distortion_coeffs) + [0.0] * max(
                0, 8 - len(intr.distortion_coeffs)
            )
            k1, k2, p1, p2, k3 = d[0], d[1], d[2], d[3], d[4]
            r2 = x * x + y * y
            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        else:
            xd, yd = x, y
        u = intr.fx * xd + intr.cx
        v = intr.fy * yd + intr.cy
        return float(u), float(v), float(p_cam[2])

    def _render_rgb_and_depth(self, view: str) -> tuple[np.ndarray, np.ndarray]:
        rgb = np.full((self.height, self.width, 3), 40, dtype=np.uint8)
        depth = np.full((self.height, self.width), 1.5, dtype=np.float32)
        if view == "front":
            u, v, z = self.project_world_point_to_front(self.target_world_xyz)
            ui, vi = int(round(u)), int(round(v))
            y0, y1 = max(0, vi - 4), min(self.height, vi + 5)
            x0, x1 = max(0, ui - 4), min(self.width, ui + 5)
            rgb[y0:y1, x0:x1] = (220, 30, 30)
            depth[y0:y1, x0:x1] = np.float32(z)
        return rgb, depth

    def get_depth(self, sensor_name: str) -> np.ndarray:
        self._assert_owner_thread()
        _, depth = self._render_rgb_and_depth(sensor_name)
        return depth

    def _build_obs(self) -> dict[str, Any]:
        obs: dict[str, Any] = {"state": self.state.copy()}
        for geom in self.camera_geometries:
            rgb, _ = self._render_rgb_and_depth(geom.sensor_name)
            obs[geom.sensor_name] = rgb
        return obs

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del options
        self._assert_owner_thread()
        self.reset_seeds.append(seed)
        self.env_step = 0
        self.state = self._initial_state()
        return self._build_obs(), {"prompt": self.task_overlay_prompt, "seed": seed}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._assert_owner_thread()
        if self.step_delay_s > 0.0:
            import time

            time.sleep(self.step_delay_s)
        arr = np.asarray(action, dtype=np.float32)
        if arr.shape != (EEF52_DIM,) or not np.isfinite(arr).all():
            raise ValueError(f"invalid EEF52 action shape={arr.shape}")
        self.actions_received.append(arr.copy())
        self.state = arr.copy()
        self.env_step += 1
        dist = float(np.linalg.norm(self.state[0:3] - self.target_world_xyz))
        success = dist < 0.03
        terminated = success
        truncated = self.env_step >= 300
        info: dict[str, Any] = {"success": success}
        if success:
            info["terminal_reason"] = "success"
        return self._build_obs(), float(success), terminated, truncated, info

    def close(self) -> None:
        self._assert_owner_thread()
        self.closed = True
