"""Non-invasive split-view RGB + metric depth capture for HandsOn Isaac Lab cameras."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

SENSOR_BY_VIEW: dict[str, str] = {
    "front": "head_camera",
    "wrist_left": "wrist_left_camera",
    "wrist_right": "wrist_right_camera",
}
EVAL_ROLE_BY_VIEW: dict[str, str] = {
    "front": "main",
    "wrist_left": "wrist_left",
    "wrist_right": "wrist_right",
}
VIEW_BY_EVAL_ROLE: dict[str, str] = {v: k for k, v in EVAL_ROLE_BY_VIEW.items()}


@dataclass(frozen=True, slots=True)
class CapturedViews:
    """Co-registered RGB, optional float32 metric depth (m), and OpenGL camera poses."""

    rgb: dict[str, np.ndarray]
    depth: dict[str, np.ndarray]
    poses_opengl: dict[str, np.ndarray]


class DepthCapture:
    """Split-view RGB-D capture avoiding Replicator LdrColorSD loss and wrist-mask crosstalk."""

    def __init__(
        self,
        *,
        native: Any | None = None,
        products: Mapping[str, Any] | None = None,
        annotators: Mapping[str, Any] | None = None,
        contract: Mapping[str, Any] | None = None,
        with_depth: bool = True,
        fallback_reader: Any | None = None,
    ) -> None:
        self._native = native
        self._products: dict[str, Any] = dict(products or {})
        self._annotators: dict[str, Any] = dict(annotators or {})
        self._contract = contract
        self._with_depth = bool(with_depth)
        self._fallback_reader = fallback_reader

    @property
    def enabled(self) -> bool:
        return bool(self._annotators) or self._fallback_reader is not None

    @property
    def has_split_view_capture(self) -> bool:
        return (
            self._native is not None
            and bool(self._products)
            and self._contract is not None
        )

    @classmethod
    def attach(cls, env: Any, *, with_depth: bool = True) -> DepthCapture:
        if callable(getattr(env, "get_depth", None)):
            return cls(
                with_depth=with_depth,
                fallback_reader=env.get_depth if with_depth else None,
            )

        native = getattr(env, "native", env)
        cameras = getattr(native, "_cameras", None)
        if not isinstance(cameras, Mapping) or not cameras:
            return cls(with_depth=False)

        try:
            from handson.evaluation import camera_contracts, cameras as handson_cameras
        except ImportError:
            return cls(with_depth=False)

        if not (set(SENSOR_BY_VIEW.values()) <= set(cameras)):
            return cls(with_depth=False)

        contract = camera_contracts.current()
        products = handson_cameras.role_render_products(cameras)
        # Replicator 1.12.27 drops LdrColorSD on IsaacLab's RGB annotators after any
        # HydraTexture toggle unless they are detached/re-attached while disabled first.
        handson_cameras.prepare_toggle_safe_annotators(cameras, products)
        handson_cameras.canonicalize_stage_lights(native, products)

        annotators: dict[str, Any] = {}
        if with_depth:
            try:
                import omni.replicator.core as rep
            except ImportError:
                rep = None
            if rep is not None:
                for view, cam_key in SENSOR_BY_VIEW.items():
                    role = EVAL_ROLE_BY_VIEW[view]
                    texture = products.get(role)
                    paths = handson_cameras.render_product_paths(cameras[cam_key])
                    if not paths:
                        continue
                    annotator = rep.AnnotatorRegistry.get_annotator(
                        "distance_to_image_plane", device="cpu"
                    )
                    if texture is not None:
                        was_enabled = bool(texture.get_updates_enabled())
                        try:
                            texture.set_updates_enabled(False)
                            annotator.attach(paths[0])
                        finally:
                            texture.set_updates_enabled(was_enabled)
                    else:
                        annotator.attach(paths[0])
                    annotators[view] = annotator

        return cls(
            native=native,
            products=products,
            annotators=annotators,
            contract=contract,
            with_depth=bool(with_depth and annotators),
        )

    def capture_split_views(self) -> CapturedViews | None:
        """Render each camera with isolated HydraTexture updates and exact wrist visibility."""
        if not self.has_split_view_capture:
            return None

        import carb.settings
        import torch
        from handson.eef52 import measured_palm_pose
        from handson.evaluation import cameras as handson_cameras
        from handson.sim.isaaclab.compat import (
            quat_isaaclab_to_wxyz,
            quat_wxyz_to_isaaclab,
        )
        from handson.sim.isaaclab.wrist_cable_visuals import update_wrist_cables

        native = self._native
        assert self._contract is not None
        cameras = native._cameras
        update_wrist_cables(native)

        poses_opengl: dict[str, np.ndarray] = {}
        for view, cam_key in SENSOR_BY_VIEW.items():
            role = EVAL_ROLE_BY_VIEW[view]
            camera = cameras[cam_key]
            spec = self._contract["cameras"][role]
            if role == "main":
                target = np.asarray(spec["nominal_world_pose_opengl"], dtype=np.float64)
            else:
                side = role.removeprefix("wrist_")
                palm_wxyz, _ = measured_palm_pose(native, side)
                target = handson_cameras.pose_matrix(
                    palm_wxyz[:3], palm_wxyz[3:7]
                ) @ np.asarray(spec["nominal_camera_to_palm_opengl"], dtype=np.float64)
            quat_wxyz = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
            camera._handson_sampled_pose = True
            try:
                camera.set_world_poses(
                    torch.tensor(
                        [target[:3, 3]], device=camera.device, dtype=torch.float32
                    ),
                    torch.tensor(
                        [quat_wxyz_to_isaaclab(quat_wxyz)],
                        device=camera.device,
                        dtype=torch.float32,
                    ),
                    convention="opengl",
                )
            finally:
                camera._handson_sampled_pose = False
            poses_opengl[view] = target

        depths: dict[str, np.ndarray] = {}

        def _capture_one(role: str) -> np.ndarray:
            view = VIEW_BY_EVAL_ROLE[role]
            camera = cameras[SENSOR_BY_VIEW[view]]
            for other_role, texture in self._products.items():
                texture.set_updates_enabled(other_role == role)
            ready = False
            for _ in range(6):
                native._sim.render()
                if hasattr(camera, "_render_data"):
                    from isaaclab_physx.renderers.isaac_rtx_renderer_utils import (
                        ensure_isaac_rtx_render_update,
                    )

                    ensure_isaac_rtx_render_update()
                ready = handson_cameras.has_frame(camera)
                if ready:
                    camera.update(0.0, force_recompute=True)
            if not ready:
                raise RuntimeError(f"No fresh RTX frame for camera role {role!r}")
            rgb = np.ascontiguousarray(
                camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3],
                dtype=np.uint8,
            )
            if self._with_depth and view in self._annotators:
                depths[view] = _sanitize_depth(self._annotators[view].get_data())

            positions, quaternions = camera._view.get_world_poses()
            if hasattr(positions, "detach"):
                positions = positions.detach().cpu().numpy()
                quaternions = quaternions.detach().cpu().numpy()
            poses_opengl[view] = handson_cameras.pose_matrix(
                positions[0], quat_isaaclab_to_wxyz(quaternions[0])
            )
            return rgb

        try:
            images_by_role, _ = handson_cameras.capture_split_views(
                _capture_one,
                native._set_wrist_obstructions_hidden,
                carb.settings.get_settings(),
                self._contract["photometry"],
            )
        finally:
            for texture in self._products.values():
                texture.set_updates_enabled(True)

        rgb_by_view = {
            VIEW_BY_EVAL_ROLE[role]: img for role, img in images_by_role.items()
        }
        return CapturedViews(rgb=rgb_by_view, depth=depths, poses_opengl=poses_opengl)

    def read_fallback_depth(
        self, sensor_name: str, obs: Mapping[str, Any] | None = None
    ) -> np.ndarray | None:
        if obs is not None:
            depth_key = f"{sensor_name}_depth"
            if depth_key in obs and obs[depth_key] is not None:
                return _sanitize_depth(obs[depth_key])
        if self._fallback_reader is not None:
            raw = self._fallback_reader(sensor_name)
            return None if raw is None else _sanitize_depth(raw)
        return None

    def close(self) -> None:
        for annotator in self._annotators.values():
            detach = getattr(annotator, "detach", None)
            if callable(detach):
                try:
                    detach()
                except Exception:
                    pass
        self._annotators.clear()


def _sanitize_depth(raw: Any) -> np.ndarray:
    if isinstance(raw, Mapping) and "data" in raw:
        raw = raw["data"]
    if hasattr(raw, "detach"):
        raw = raw.detach().cpu().numpy()
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"expected 2D depth array, got shape {arr.shape}")
    out = np.ascontiguousarray(arr, dtype=np.float32)
    invalid = ~np.isfinite(out) | (out <= 0.0)
    if invalid.any():
        out = out.copy()
        out[invalid] = np.nan
    return out
