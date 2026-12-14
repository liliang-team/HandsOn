"""Non-invasive metric depth capture for HandsOn Isaac Lab cameras."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

SENSOR_BY_ROLE: dict[str, str] = {
    "front": "head_camera",
    "wrist_left": "wrist_left_camera",
    "wrist_right": "wrist_right_camera",
}


class DepthCapture:
    """Reads metric float32 depth (meters, NaN for invalid) aligned with HandsOn RGB views."""

    def __init__(
        self,
        *,
        annotators: Mapping[str, Any] | None = None,
        fallback_reader: Any | None = None,
    ) -> None:
        self._annotators: dict[str, Any] = dict(annotators or {})
        self._fallback_reader = fallback_reader

    @property
    def enabled(self) -> bool:
        return bool(self._annotators) or self._fallback_reader is not None

    @classmethod
    def attach(cls, env: Any) -> DepthCapture:
        if callable(getattr(env, "get_depth", None)):
            return cls(fallback_reader=env.get_depth)

        native = getattr(env, "native", env)
        cameras = getattr(native, "_cameras", None)
        if not isinstance(cameras, Mapping):
            return cls()

        try:
            import omni.replicator.core as rep
            from handson.evaluation import cameras as handson_cameras
        except ImportError:
            return cls()

        products = handson_cameras.role_render_products(cameras)
        role_map = {
            "front": "main",
            "wrist_left": "wrist_left",
            "wrist_right": "wrist_right",
        }
        annotators: dict[str, Any] = {}
        for sensor_name, cam_key in SENSOR_BY_ROLE.items():
            if cam_key not in cameras:
                continue
            eval_role = role_map[sensor_name]
            texture = products.get(eval_role)
            paths = handson_cameras.render_product_paths(cameras[cam_key])
            if not paths:
                continue
            annotator = rep.AnnotatorRegistry.get_annotator(
                "distance_to_image_plane", device="cpu"
            )
            if texture is not None:
                enabled = texture.get_updates_enabled()
                try:
                    texture.set_updates_enabled(False)
                    annotator.attach(paths[0])
                finally:
                    texture.set_updates_enabled(enabled)
            else:
                annotator.attach(paths[0])
            annotators[sensor_name] = annotator

        return cls(annotators=annotators)

    def read(
        self, sensor_name: str, obs: Mapping[str, Any] | None = None
    ) -> np.ndarray | None:
        if obs is not None:
            depth_key = f"{sensor_name}_depth"
            if depth_key in obs and obs[depth_key] is not None:
                return _sanitize_depth(obs[depth_key])

        if self._fallback_reader is not None:
            raw = self._fallback_reader(sensor_name)
            return None if raw is None else _sanitize_depth(raw)

        annotator = self._annotators.get(sensor_name)
        if annotator is None:
            return None
        data = annotator.get_data()
        if data is None:
            return None
        if isinstance(data, Mapping) and "data" in data:
            data = data["data"]
        return _sanitize_depth(data)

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
