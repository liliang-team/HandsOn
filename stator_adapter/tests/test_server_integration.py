"""End-to-end integration tests: StatorServer -> stator-robots -> stator-agent AgentRuntime."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import pytest

from stator.client import Pose3D, RobotClient

from handson_stator.backend import build_stator_server
from handson_stator.codec import DEFAULT_RIGHT_HAND_JOINTS
from handson_stator.dispatcher import MainThreadDispatcher
from handson_stator.session import HandsOnSession
from fake_env import FakeHandsOnEnv


@contextmanager
def _running_handson_server(
    *,
    target_world_xyz: tuple[float, float, float] = (0.05, -0.04, 0.88),
    front_distortion: tuple[float, ...] = (),
    step_delay_s: float = 0.0,
) -> Iterator[tuple[str, FakeHandsOnEnv]]:
    ready = threading.Event()
    holder: dict[str, Any] = {}

    def _owner_main() -> None:
        try:
            tid = threading.get_ident()
            env = FakeHandsOnEnv(
                owner_thread_id=tid,
                target_world_xyz=target_world_xyz,
                front_distortion=front_distortion,
                step_delay_s=step_delay_s,
            )
            dispatcher = MainThreadDispatcher()
            session = HandsOnSession(
                env,
                task="t24_place_ball_in_bowl",
                seed=0,
                with_depth=True,
                rectify_front=True,
            )
            server = build_stator_server(session, dispatcher, enable_shm=False)
            bound_addr = server.start("127.0.0.1:0")
            holder["target"] = bound_addr
            holder["env"] = env
            holder["dispatcher"] = dispatcher
            holder["session"] = session
            holder["server"] = server
        except BaseException as exc:
            holder["error"] = exc
            ready.set()
            return
        ready.set()
        try:
            dispatcher.run_forever()
        finally:
            server.stop(grace_s=1.0)
            session.close()

    thread = threading.Thread(target=_owner_main, name="fake-isaac-main", daemon=True)
    thread.start()
    assert ready.wait(timeout=10.0), "server failed to start"
    if "error" in holder:
        raise holder["error"]
    try:
        yield holder["target"], holder["env"], holder["session"]
    finally:
        holder["session"].request_stop()
        holder["dispatcher"].stop()
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert holder["env"].closed


def test_stator_client_observe_tools_move_and_stop() -> None:
    with _running_handson_server() as (target, env, _session):
        with RobotClient(target, acquire_lease=True) as client:
            spec = client.describe()
            assert spec.robot_type == "handson_rokae_wuji"
            assert {g.name for g in spec.groups} == {
                "right_arm",
                "left_arm",
                "right_hand",
                "left_hand",
            }
            assert {s.name for s in spec.sensors} == {
                "front",
                "front_depth",
                "wrist_left",
                "wrist_left_depth",
                "wrist_right",
                "wrist_right_depth",
            }

            tf_res = client.tools.call(
                "tf.lookup",
                {"target_frame": "world", "source_frame": "front_optical_frame"},
            )
            assert tf_res.ok
            assert tf_res.result["frame_id"] == "world"

            status_res = client.tools.call("sim.status", {})
            assert status_res.ok
            assert status_res.result["task"] == "t24_place_ball_in_bowl"
            assert status_res.result["env_step"] == 0

            reset_res = client.tools.call("sim.reset", {"seed": 42})
            assert reset_res.ok
            assert reset_res.result["seed"] == 42
            assert env.reset_seeds[-1] == 42

            snap = client.observe(images=["front", "front_depth"], pin_images=True)
            assert snap.image("front").shape == (120, 160, 3)
            assert snap.image("front_depth").dtype == np.float32
            assert snap.groups["right_arm"].tcp_pose is not None

            goal_pose = Pose3D("world", 0.05, -0.04, 0.88, 0.0, 0.0, 0.0, 1.0)
            move_res = client.move_lin({"right_arm": goal_pose}, duration_s=0.2)
            assert move_res.ok
            assert len(env.actions_received) == 6
            after = client.observe()
            assert after.groups["right_arm"].tcp_pose.x == pytest.approx(0.05, abs=1e-4)
            assert after.groups["left_arm"].tcp_pose.y == pytest.approx(0.25, abs=1e-4)

            done_status = client.tools.call("sim.status", {})
            assert done_status.ok
            assert done_status.result["success"] is True
            assert done_status.result["terminated"] is True

            stop_res = client.stop("controlled_stop")
            assert stop_res.ok
            assert stop_res.stop_confirmed == "true"


def test_stop_interrupts_in_flight_move() -> None:
    with _running_handson_server(step_delay_s=0.02) as (target, env, session):
        with RobotClient(target, acquire_lease=True) as mover:
            goal = Pose3D("world", 0.4, -0.2, 1.05, 0.0, 0.0, 0.0, 1.0)
            result_box: list[Any] = []

            def _do_move() -> None:
                result_box.append(
                    mover.move_lin({"right_arm": goal}, duration_s=1.0, check=False)
                )

            t = threading.Thread(target=_do_move)
            t.start()
            time.sleep(0.08)
            session.request_stop()
            t.join(timeout=5.0)
            assert result_box and result_box[0].status == "canceled"
            assert 1 <= len(env.actions_received) < 30


def test_stator_agent_full_rua_perception_and_motion_loop() -> None:
    stator_robots = pytest.importorskip("stator.robots")
    agent_mod = pytest.importorskip("stator.agent")
    agent_cfg = pytest.importorskip("stator.agent.runtime.config")
    perc_mod = pytest.importorskip("stator.perception")

    # Validate shipped YAML config with stator-agent's strict loader.
    yaml_path = (
        Path(__file__).resolve().parents[1] / "configs" / "stator_agent_handson.yaml"
    )
    body_cfg = agent_cfg.load_body_config(yaml_path)
    assert body_cfg.base_frame == "world"

    class _RedBlobSegmenter:
        def segment(
            self,
            rgb: np.ndarray,
            *,
            text: str | None = None,
            points_xy: np.ndarray | None = None,
            point_labels: np.ndarray | None = None,
            box_xyxy: np.ndarray | None = None,
            min_score: float = 0.0,
        ) -> Any:
            del text, points_xy, point_labels, box_xyxy, min_score
            mask = (rgb[:, :, 0] > 180) & (rgb[:, :, 1] < 80)
            return perc_mod.SegmentationResult(
                masks=mask[None, :, :],
                scores=np.array([0.99], dtype=np.float32),
                boxes_xyxy=None,
                provenance=perc_mod.ModelProvenance(
                    model_name="red_blob_test",
                    model_version="1",
                    weights_sha256="test",
                    profile="segment.v1",
                    endpoint="local",
                    latency_ms=0.1,
                ),
            )

    target_xyz = (0.05, -0.04, 0.88)
    with _running_handson_server(
        target_world_xyz=target_xyz,
        front_distortion=(0.00365, -0.0413, 0.00017, 0.00002, 0.0291),
    ) as (target, env, _session):
        with stator_robots.connect(target) as robot:
            runtime = agent_mod.AgentRuntime(
                robot,
                agent_mod.PerceptionBundle(segmenter=_RedBlobSegmenter()),
                base_frame="world",
                tf_timeout_s=1.0,
            )
            bundle = runtime.observe_bundle("front", "front_depth")
            assert bundle.rgb.shape == (120, 160, 3)
            assert bundle.depth_m.dtype == np.float32

            located = runtime.locate_object_3d("front", "front_depth", text="red ball")
            assert located.frame_id == "world"
            pos_err_m = float(
                np.linalg.norm(
                    np.array([located.pose.x, located.pose.y, located.pose.z])
                    - np.array(target_xyz)
                )
            )
            assert pos_err_m < 0.015, (
                f"3D unprojection error too large: {pos_err_m:.4f}m"
            )

            hand_target = [0.0] * 20
            hand_target[0] = 0.4
            hand_target[4] = 0.5
            hand_res = runtime.move_ptp("right_hand", hand_target, duration_s=0.15)
            assert hand_res["ok"] is True
            assert env.state[6] == pytest.approx(0.4, abs=1e-4)
            assert env.state[10] == pytest.approx(0.5, abs=1e-4)

            with runtime.servo_session(["right_arm"]) as servo:
                servo_res = servo.send_pose(
                    Pose3D("world", 0.12, -0.18, 1.0, 0.0, 0.0, 0.0, 1.0),
                    ttl_s=0.5,
                )
                assert servo_res.ok

            move_res = runtime.move_lin(
                "right_arm",
                Pose3D(
                    "world",
                    located.pose.x,
                    located.pose.y,
                    located.pose.z,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                duration_s=0.2,
            )
            assert move_res["ok"] is True

            status = robot.call_tool("sim.status", {})
            assert status.ok and status.result["success"] is True
