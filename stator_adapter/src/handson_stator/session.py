"""Main-thread owner for a single HandsOn Isaac Sim episode."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import threading
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from stator.core.embodiment import EmbodimentSpec
from stator.core.geometry import CameraIntrinsics, Pose3D, Stamp
from stator.server import (
    BackendObservation,
    ExecutionOutcome,
    PlannedMove,
    PlannedServo,
    RawImage,
    StopOutcome,
)

from handson_stator.codec import (
    CONTROL_HZ,
    DEFAULT_LEFT_HAND_JOINTS,
    DEFAULT_RIGHT_HAND_JOINTS,
    EEF52_DIM,
    LEFT_PALM_FRAME,
    RIGHT_PALM_FRAME,
    WORLD_FRAME,
    CameraGeometry,
    Rectifier,
    build_embodiment_spec,
    eef52_to_observation,
    opengl_to_opencv_se3,
    plan_move_to_eef52_ticks,
    plan_servo_to_eef52_ticks,
    pose_to_world_matrix,
    resolve_relative_tf,
)
from handson_stator.depth import EVAL_ROLE_BY_VIEW, SENSOR_BY_VIEW, DepthCapture

VIEW_NAMES: tuple[str, ...] = ("front", "wrist_left", "wrist_right")


@dataclass(frozen=True, slots=True)
class EpisodeStatus:
    """JSON-serializable status snapshot for sim.reset and sim.status tools."""

    task: str
    seed: int | None
    prompt: str
    env_step: int
    max_steps: int
    terminated: bool
    truncated: bool
    success: bool | None
    terminal_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "seed": self.seed,
            "prompt": self.prompt,
            "env_step": self.env_step,
            "max_steps": self.max_steps,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "success": self.success,
            "terminal_reason": self.terminal_reason,
        }


def _wxyz_pose_to_matrix(
    position: Sequence[float], quat_wxyz: Sequence[float]
) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 3] = np.asarray(position, dtype=np.float64)
    q = np.asarray(quat_wxyz, dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    return mat


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


class HandsOnSession:
    """Single-threaded owner of a HandsOn EEF52PolicyWrapper environment."""

    def __init__(
        self,
        env: Any,
        *,
        task: str,
        seed: int | None = None,
        robot_id: str | None = None,
        with_depth: bool = True,
        rectify_front: bool = True,
    ) -> None:
        self._env = env
        self._native = getattr(env, "native", env)
        self._task_spec = getattr(env, "task_spec", None)
        self._task_adapter = (
            self._task_spec.evaluation_adapter(
                getattr(self._native, "paper_variant", None)
            )
            if self._task_spec is not None
            else None
        )
        self._task = task
        self._seed = seed
        self._robot_id = robot_id or f"handson_{task}"
        self._rectify_front = bool(rectify_front)
        self._stop_event = threading.Event()

        self._control_hz = self._detect_control_hz()
        self._right_hand_joints = DEFAULT_RIGHT_HAND_JOINTS
        self._left_hand_joints = DEFAULT_LEFT_HAND_JOINTS

        self._depth_capture = DepthCapture.attach(env, with_depth=with_depth)
        self._include_depth = bool(with_depth and self._depth_capture.enabled)

        self._last_obs: dict[str, Any] = {}
        self._latest_state = np.zeros(EEF52_DIM, dtype=np.float32)
        self._held_target = np.zeros(EEF52_DIM, dtype=np.float32)
        self._rgb_cache: dict[str, RawImage] = {}
        self._depth_cache: dict[str, RawImage] = {}
        self._camera_poses_opengl: dict[str, np.ndarray] = {}
        self._last_stamp = self._make_stamp()

        self._terminated = False
        self._truncated = False
        self._success: bool | None = None
        self._terminal_reason = ""
        self._prompt = self._task

        initial_obs, info = self._env.reset(seed=seed)
        self._last_obs = dict(initial_obs)
        self._prompt = self._resolve_prompt(info, seed=seed)

        initial_capture = self._depth_capture.capture_split_views()
        if initial_capture is not None:
            self._camera_poses_opengl = dict(initial_capture.poses_opengl)
            initial_views = initial_capture.rgb
        else:
            initial_views = {
                view: np.asarray(self._last_obs[view])
                for view in VIEW_NAMES
                if view in self._last_obs and self._last_obs[view] is not None
            }

        raw_cameras = self._discover_cameras(initial_views)
        self._rectifiers: dict[str, Rectifier] = {}
        exposed_cameras: list[CameraGeometry] = []
        for cam in raw_cameras:
            rect: Rectifier | None = None
            if self._rectify_front and cam.sensor_name == "front":
                rect = Rectifier.from_intrinsics(
                    cam.intrinsics, width=cam.width, height=cam.height
                )
            if rect is not None:
                self._rectifiers[cam.sensor_name] = rect
                exposed_cameras.append(
                    CameraGeometry(
                        sensor_name=cam.sensor_name,
                        role=cam.role,
                        frame_id=cam.frame_id,
                        width=cam.width,
                        height=cam.height,
                        intrinsics=rect.rectified_intrinsics,
                    )
                )
            else:
                exposed_cameras.append(cam)

        self._cameras: dict[str, CameraGeometry] = {
            cam.sensor_name: cam for cam in exposed_cameras
        }
        self._spec = build_embodiment_spec(
            task=self._task,
            robot_id=self._robot_id,
            right_hand_joints=self._right_hand_joints,
            left_hand_joints=self._left_hand_joints,
            cameras=exposed_cameras,
            include_depth=self._include_depth,
        )

        self._update_from_obs(
            self._last_obs,
            captured=initial_capture,
            reset_held=True,
        )

    def _detect_control_hz(self) -> float:
        dt = getattr(self._native, "_control_dt", None)
        if isinstance(dt, (int, float)) and math.isfinite(dt) and dt > 0.0:
            return float(round(1.0 / float(dt)))
        return CONTROL_HZ

    def _sim_step(self) -> int:
        return int(getattr(self._native, "env_step", 0))

    def _max_steps(self) -> int:
        time_limit = getattr(self._native, "_time_limit", None)
        if (
            isinstance(time_limit, (int, float))
            and math.isfinite(time_limit)
            and time_limit > 0
        ):
            return int(math.ceil(float(time_limit) * self._control_hz))
        return 0

    def _make_stamp(self) -> Stamp:
        mono_ns = time.monotonic_ns()
        sim_ns = int(round((self._sim_step() / self._control_hz) * 1e9))
        return Stamp(
            source_ns=sim_ns,
            clock_domain="ros_sim",
            age_s=0.0,
            server_monotonic_ns=mono_ns,
            wall_time_ns=time.time_ns(),
        )

    def _resolve_prompt(
        self,
        info: Mapping[str, Any] | None,
        *,
        seed: int | None = None,
    ) -> str:
        # Goal-conditioned HandsOn tasks sample target identity on reset; bind via
        # handson.evaluation.goals so the RUA receives the concrete target instruction.
        if self._task_spec is not None and self._sim_step() == 0:
            try:
                from handson.evaluation import goals as handson_goals

                bound = handson_goals.bind(
                    self._native,
                    self._task,
                    seed=0 if seed is None else int(seed),
                    paper_variant=getattr(self._native, "paper_variant", None),
                )
                canonical = bound.get("canonical_prompt") or bound.get("prompt")
                if isinstance(canonical, str) and canonical.strip():
                    return canonical.strip()
            except Exception:
                pass

        if isinstance(info, Mapping):
            for key in ("prompt", "instruction", "task_prompt"):
                val = info.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        for obj in (self._env, getattr(self._env, "unwrapped", None), self._native):
            if obj is None:
                continue
            getter = getattr(obj, "task_overlay_prompt_getter", None)
            if callable(getter):
                try:
                    text = getter()
                    if isinstance(text, str) and text.strip():
                        return text.strip()
                except Exception:
                    pass
            text = getattr(obj, "task_overlay_prompt", None)
            if isinstance(text, str) and text.strip():
                return text.strip()
        return self._task

    def _discover_cameras(
        self, view_arrays: Mapping[str, np.ndarray]
    ) -> list[CameraGeometry]:
        custom = getattr(self._env, "camera_geometries", None)
        if custom is not None:
            return list(custom)

        contract: Mapping[str, Any] | None = None
        try:
            from handson.evaluation import camera_contracts

            contract = camera_contracts.current()
        except Exception:
            contract = None

        native_cams = getattr(self._native, "_cameras", {}) or {}
        geoms: list[CameraGeometry] = []
        for view in VIEW_NAMES:
            if view not in view_arrays:
                continue
            img = np.asarray(view_arrays[view])
            height, width = int(img.shape[0]), int(img.shape[1])
            eval_role = EVAL_ROLE_BY_VIEW[view]
            intrinsics = self._extract_camera_intrinsics(
                view=view,
                eval_role=eval_role,
                width=width,
                height=height,
                native_cams=native_cams,
                contract=contract,
            )
            geoms.append(
                CameraGeometry(
                    sensor_name=view,
                    role=eval_role,
                    frame_id=f"{view}_optical_frame",
                    width=width,
                    height=height,
                    intrinsics=intrinsics,
                )
            )
        return geoms

    def _extract_camera_intrinsics(
        self,
        *,
        view: str,
        eval_role: str,
        width: int,
        height: int,
        native_cams: Mapping[str, Any],
        contract: Mapping[str, Any] | None,
    ) -> CameraIntrinsics:
        if contract is not None and eval_role in contract.get("cameras", {}):
            spec = contract["cameras"][eval_role]
            contract_h, contract_w = (
                int(spec["image_hwc"][0]),
                int(spec["image_hwc"][1]),
            )
            k_eff = np.asarray(spec["K_effective"], dtype=np.float64).copy()
            if (contract_h, contract_w) != (height, width):
                k_eff[0, :] *= width / contract_w
                k_eff[1, :] *= height / contract_h
            d_eff = spec.get("D_effective") or ()
            d_tuple = tuple(float(c) for c in d_eff) if len(d_eff) > 0 else ()
            dist_model = "plumb_bob" if any(abs(c) > 1e-12 for c in d_tuple) else ""
            return CameraIntrinsics.from_matrix(
                k_eff,
                distortion_model=dist_model,
                distortion_coeffs=d_tuple,
            )

        sensor_key = SENSOR_BY_VIEW.get(view)
        cam = native_cams.get(sensor_key) if sensor_key else None
        if (
            cam is not None
            and hasattr(cam, "data")
            and hasattr(cam.data, "intrinsic_matrices")
        ):
            k_mat = _to_numpy(cam.data.intrinsic_matrices)[0]
            return CameraIntrinsics.from_matrix(k_mat)

        focal = float(max(width, height))
        return CameraIntrinsics(fx=focal, fy=focal, cx=width / 2.0, cy=height / 2.0)

    def _camera_world_poses_opengl(self) -> dict[str, np.ndarray]:
        custom_fn = getattr(self._env, "camera_world_poses_opengl", None)
        if callable(custom_fn):
            return {k: np.asarray(v, dtype=np.float64) for k, v in custom_fn().items()}

        if self._camera_poses_opengl:
            return {k: v.copy() for k, v in self._camera_poses_opengl.items()}

        native_cams = getattr(self._native, "_cameras", {}) or {}
        uses_xyzw = bool(getattr(self._native, "_isaaclab_uses_xyzw", False))
        poses: dict[str, np.ndarray] = {}
        for view, sensor_key in SENSOR_BY_VIEW.items():
            cam = native_cams.get(sensor_key)
            if cam is None:
                continue
            positions, quaternions = cam._view.get_world_poses()
            pos = _to_numpy(positions)[0]
            quat = _to_numpy(quaternions)[0]
            if uses_xyzw:
                quat = quat[[3, 0, 1, 2]]
            poses[view] = _wxyz_pose_to_matrix(pos, quat)
        return poses

    def _all_world_frames(self) -> dict[str, np.ndarray]:
        obs = eef52_to_observation(
            self._latest_state,
            right_hand_joints=self._right_hand_joints,
            left_hand_joints=self._left_hand_joints,
            stamp=self._last_stamp,
        )
        frames: dict[str, np.ndarray] = {
            WORLD_FRAME: np.eye(4, dtype=np.float64),
            RIGHT_PALM_FRAME: pose_to_world_matrix(obs.groups["right_arm"].tcp_pose),
            LEFT_PALM_FRAME: pose_to_world_matrix(obs.groups["left_arm"].tcp_pose),
        }
        for view, t_opengl in self._camera_world_poses_opengl().items():
            cam_geom = self._cameras.get(view)
            frame_id = (
                cam_geom.frame_id if cam_geom is not None else f"{view}_optical_frame"
            )
            frames[frame_id] = opengl_to_opencv_se3(t_opengl)
        return frames

    def _update_from_obs(
        self,
        obs: Mapping[str, Any],
        *,
        captured: Any | None = None,
        reset_held: bool,
    ) -> None:
        self._last_obs = dict(obs)
        state = np.asarray(obs["state"], dtype=np.float32).reshape(EEF52_DIM)
        self._latest_state = state.copy()
        if reset_held:
            self._held_target = state.copy()
        self._last_stamp = self._make_stamp()

        if captured is not None:
            self._camera_poses_opengl = dict(captured.poses_opengl)

        for view in self._cameras:
            rgb: np.ndarray | None = None
            if captured is not None and view in captured.rgb:
                rgb = np.ascontiguousarray(captured.rgb[view], dtype=np.uint8)
            elif view in obs and obs[view] is not None:
                rgb = np.ascontiguousarray(obs[view], dtype=np.uint8)
            if rgb is not None:
                rect = self._rectifiers.get(view)
                if rect is not None:
                    rgb = rect.remap_rgb(rgb)
                self._rgb_cache[view] = RawImage(
                    array=rgb, stamp=self._last_stamp, encoding="rgb8"
                )

            if self._include_depth:
                depth: np.ndarray | None = None
                if captured is not None and view in captured.depth:
                    depth = captured.depth[view]
                else:
                    depth = self._depth_capture.read_fallback_depth(view, obs=obs)
                if depth is not None:
                    rect = self._rectifiers.get(view)
                    if rect is not None:
                        depth = rect.remap_depth(depth)
                    self._depth_cache[f"{view}_depth"] = RawImage(
                        array=depth, stamp=self._last_stamp, encoding="32FC1"
                    )

    def _update_outcome(
        self,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any] | None,
    ) -> None:
        self._terminated = bool(terminated)
        self._truncated = bool(truncated)
        if isinstance(info, Mapping):
            # Native HandsOn Isaac Lab envs report `info["succeed"]`; fall back to
            # `success` / `is_success` for generic gym test doubles.
            for key in ("succeed", "success", "is_success"):
                if key in info and info[key] is not None:
                    self._success = bool(info[key])
                    break
            if "terminal_reason" in info and isinstance(info["terminal_reason"], str):
                self._terminal_reason = info["terminal_reason"]
            elif self._task_adapter is not None:
                try:
                    reason = self._task_adapter.terminal_reason(
                        {
                            "reward": float(reward),
                            "terminated": bool(terminated),
                            "truncated": bool(truncated),
                            "info": dict(info),
                        },
                        env=self._native,
                    )
                    if reason:
                        self._terminal_reason = str(reason)
                except Exception:
                    pass
            if not self._terminal_reason:
                if self._success is True:
                    self._terminal_reason = "success"
                elif self._truncated:
                    self._terminal_reason = "timeout"

    def describe(self) -> EmbodimentSpec:
        return self._spec

    def observe(self) -> BackendObservation:
        return eef52_to_observation(
            self._latest_state,
            right_hand_joints=self._right_hand_joints,
            left_hand_joints=self._left_hand_joints,
            stamp=self._last_stamp,
        )

    def get_image(self, sensor: str) -> RawImage | None:
        if sensor in self._rgb_cache:
            return self._rgb_cache[sensor]
        return self._depth_cache.get(sensor)

    def lookup_tf(self, target_frame: str, source_frame: str) -> Pose3D:
        return resolve_relative_tf(self._all_world_frames(), target_frame, source_frame)

    def request_stop(self) -> None:
        self._stop_event.set()

    def finalize_stop(self, level: str, groups: tuple[str, ...] | None) -> StopOutcome:
        del level, groups
        self._held_target = self._latest_state.copy()
        self._stop_event.clear()
        return StopOutcome("true", "succeeded")

    def _step_physics_once(
        self, action: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Step one 30 Hz tick, avoiding redundant per-tick native RGB renders when split-view owns capture."""
        if self._depth_capture.has_split_view_capture and hasattr(self._env, "control"):
            prev_img = getattr(self._native, "image_obs", False)
            try:
                if hasattr(self._native, "image_obs"):
                    self._native.image_obs = False
                _raw, reward, terminated, truncated, info = self._env.control.step(
                    action
                )
                state, _ = self._env.control.state()
                return (
                    {"state": state},
                    float(reward),
                    bool(terminated),
                    bool(truncated),
                    dict(info or {}),
                )
            finally:
                if hasattr(self._native, "image_obs"):
                    self._native.image_obs = prev_img
        obs, reward, terminated, truncated, info = self._env.step(action)
        return (
            dict(obs),
            float(reward),
            bool(terminated),
            bool(truncated),
            dict(info or {}),
        )

    def _run_ticks(
        self,
        ticks: Sequence[np.ndarray],
        *,
        deadline_mono: float | None = None,
    ) -> ExecutionOutcome:
        self._stop_event.clear()
        last_obs: dict[str, Any] | None = None
        outcome = ExecutionOutcome("succeeded")

        for action in ticks:
            if self._stop_event.is_set():
                self._held_target = self._latest_state.copy()
                outcome = ExecutionOutcome("canceled", "Stopped by Stop request")
                break
            if deadline_mono is not None and time.monotonic() > deadline_mono:
                self._held_target = self._latest_state.copy()
                outcome = ExecutionOutcome("timeout_unknown", "Move deadline exceeded")
                break
            obs, reward, terminated, truncated, info = self._step_physics_once(action)
            self._held_target = np.asarray(action, dtype=np.float32).copy()
            self._latest_state = np.asarray(obs["state"], dtype=np.float32).reshape(
                EEF52_DIM
            )
            last_obs = obs
            self._update_outcome(reward, terminated, truncated, info)
            if self._terminated or self._truncated:
                break

        if last_obs is not None:
            captured = self._depth_capture.capture_split_views()
            self._update_from_obs(last_obs, captured=captured, reset_held=False)
        return outcome

    def execute_move(
        self,
        planned: PlannedMove,
        *,
        timeout_s: float | None = None,
    ) -> ExecutionOutcome:
        ticks = plan_move_to_eef52_ticks(
            planned,
            self._held_target,
            right_hand_joints=self._right_hand_joints,
            left_hand_joints=self._left_hand_joints,
            control_hz=self._control_hz,
        )
        deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        return self._run_ticks(ticks, deadline_mono=deadline)

    def execute_servo(self, planned: PlannedServo) -> ExecutionOutcome:
        ticks = plan_servo_to_eef52_ticks(
            planned,
            self._held_target,
            right_hand_joints=self._right_hand_joints,
            left_hand_joints=self._left_hand_joints,
            control_hz=self._control_hz,
        )
        return self._run_ticks(ticks)

    def reset(self, *, seed: int | None = None) -> EpisodeStatus:
        self._stop_event.clear()
        effective_seed = self._seed if seed is None else int(seed)
        self._seed = effective_seed
        obs, info = self._env.reset(seed=effective_seed)
        self._terminated = False
        self._truncated = False
        self._success = None
        self._terminal_reason = ""
        self._prompt = self._resolve_prompt(info, seed=effective_seed)
        captured = self._depth_capture.capture_split_views()
        self._update_from_obs(obs, captured=captured, reset_held=True)
        return self.status()

    def status(self) -> EpisodeStatus:
        return EpisodeStatus(
            task=self._task,
            seed=self._seed,
            prompt=self._prompt,
            env_step=self._sim_step(),
            max_steps=self._max_steps(),
            terminated=self._terminated,
            truncated=self._truncated,
            success=self._success,
            terminal_reason=self._terminal_reason,
        )

    def close(self) -> None:
        self._depth_capture.close()
        close_fn = getattr(self._env, "close", None)
        if callable(close_fn):
            close_fn()
