"""Stator RobotBackend proxy and ToolService definitions for HandsOn."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from stator.core.control import StopLevel
from stator.core.embodiment import EmbodimentSpec
from stator.core.geometry import Pose3D
from stator.server import (
    BackendObservation,
    ExecutionOutcome,
    PlannedMove,
    PlannedServo,
    RawImage,
    StatorServer,
    StopOutcome,
    ToolDefinition,
)

from handson_stator.codec import tf_pose_to_tool_dict
from handson_stator.dispatcher import MainThreadDispatcher
from handson_stator.session import HandsOnSession


class HandsOnBackend:
    """Thread-safe RobotBackend delegating all Isaac Sim work to MainThreadDispatcher."""

    def __init__(
        self,
        session: HandsOnSession,
        dispatcher: MainThreadDispatcher,
    ) -> None:
        self._session = session
        self._dispatcher = dispatcher
        self._spec = session.describe()

    def describe(self) -> EmbodimentSpec:
        return self._spec

    def observe(self) -> BackendObservation:
        return self._dispatcher.submit(self._session.observe)

    def get_image(self, sensor: str) -> RawImage | None:
        return self._dispatcher.submit(lambda: self._session.get_image(sensor))

    def tf_lookup(self, target_frame: str, source_frame: str) -> Pose3D:
        return self._dispatcher.submit(
            lambda: self._session.lookup_tf(target_frame, source_frame)
        )

    def execute_move(
        self,
        planned: PlannedMove,
        *,
        wait: bool = True,
        timeout_s: float | None = None,
    ) -> ExecutionOutcome:
        del wait
        return self._dispatcher.submit(
            lambda: self._session.execute_move(planned, timeout_s=timeout_s)
        )

    def execute_servo(self, planned: PlannedServo) -> ExecutionOutcome:
        return self._dispatcher.submit(lambda: self._session.execute_servo(planned))

    def stop(
        self,
        level: StopLevel,
        groups: tuple[str, ...] | None = None,
    ) -> StopOutcome:
        self._session.request_stop()
        return self._dispatcher.submit(
            lambda: self._session.finalize_stop(level, groups)
        )

    def tool_definitions(self) -> tuple[ToolDefinition, ...]:
        def _handle_tf_lookup(args: Mapping[str, Any]) -> dict[str, Any]:
            target = str(args.get("target_frame", "")).strip()
            source = str(args.get("source_frame", "")).strip()
            if not target or not source:
                raise ValueError(
                    "tf.lookup requires non-empty target_frame and source_frame"
                )
            pose = self.tf_lookup(target, source)
            return tf_pose_to_tool_dict(pose)

        def _handle_sim_reset(args: Mapping[str, Any]) -> dict[str, Any]:
            raw_seed = args.get("seed")
            seed = None if raw_seed is None else int(raw_seed)
            status = self._dispatcher.submit(lambda: self._session.reset(seed=seed))
            return status.to_dict()

        def _handle_sim_status(args: Mapping[str, Any]) -> dict[str, Any]:
            del args
            status = self._dispatcher.submit(self._session.status)
            return status.to_dict()

        return (
            ToolDefinition(
                name="tf.lookup",
                handler=_handle_tf_lookup,
                description="Look up SE(3) transform T_target_source in OpenCV optical / world conventions.",
                input_schema={
                    "type": "object",
                    "required": ["target_frame", "source_frame"],
                    "properties": {
                        "target_frame": {"type": "string"},
                        "source_frame": {"type": "string"},
                    },
                },
                read_only=True,
            ),
            ToolDefinition(
                name="sim.reset",
                handler=_handle_sim_reset,
                description="Reset the current HandsOn episode and return prompt and status.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "seed": {"type": "integer"},
                    },
                },
                read_only=False,
                required_resource="body",
            ),
            ToolDefinition(
                name="sim.status",
                handler=_handle_sim_status,
                description="Read current HandsOn episode step, prompt, termination, and native success.",
                input_schema={"type": "object", "properties": {}},
                read_only=True,
            ),
        )


def build_stator_server(
    session: HandsOnSession,
    dispatcher: MainThreadDispatcher,
    *,
    enable_shm: bool = True,
) -> StatorServer:
    """Create a StatorServer wired to HandsOnBackend and Plane 1 tools."""
    backend = HandsOnBackend(session, dispatcher)
    return StatorServer(
        backend,
        tools=backend.tool_definitions(),
        tf_lookup=backend.tf_lookup,
        serialize_backend=False,
        enable_shm=enable_shm,
    )
