"""CLI launcher serving a single HandsOn Isaac Sim task over Stator gRPC."""

from __future__ import annotations

import argparse
import os
import signal
import sys
from typing import Sequence

from stator.server import setup_logging

from handson_stator.backend import build_stator_server
from handson_stator.dispatcher import MainThreadDispatcher
from handson_stator.session import HandsOnSession


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="handson-stator-serve",
        description="Serve a TsinghuaC3I/HandsOn Isaac Sim task over stator.api.v1 gRPC.",
    )
    parser.add_argument(
        "--task",
        default="t24_place_ball_in_bowl",
        help="HandsOn task identifier (use --list-tasks to print all 66 tasks).",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="Print available HandsOn task identifiers and exit.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Initial episode reset seed."
    )
    parser.add_argument("--host", default="127.0.0.1", help="gRPC bind host.")
    parser.add_argument("--port", type=int, default=50051, help="gRPC bind port.")
    parser.add_argument(
        "--robot-id",
        default=None,
        help="Optional Stator station robot_id (defaults to handson_<task>).",
    )
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Isaac Sim headless (default: True).",
    )
    parser.add_argument(
        "--with-depth",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Attach Replicator metric depth annotators to cameras (default: True).",
    )
    parser.add_argument(
        "--rectify-front",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Undistort front RGB and depth to a zero-distortion pinhole model (default: True).",
    )
    parser.add_argument(
        "--enable-shm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Stator POSIX shared memory image transport (default: True).",
    )
    parser.add_argument(
        "--randomize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable HandsOn task randomization on reset (default: True).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    setup_logging()

    from handson.tasks import CONFIG_MAPPING

    if args.list_tasks:
        for name in sorted(CONFIG_MAPPING):
            print(name)
        return 0

    if args.task not in CONFIG_MAPPING:
        print(f"Unknown HandsOn task: {args.task!r}", file=sys.stderr)
        return 2

    # Ensure abc_collection_env initializes live RTX recording cameras instead of
    # deferring to grey placeholder frames.
    os.environ["HANDSON_ISAACLAB_DEFER_CAMERA_RENDER"] = "0"

    from handson.evaluation import camera_contracts, cameras as handson_cameras
    from handson.tasks.registry import TASKS

    handson_cameras.install_launcher("physx")
    TASKS[args.task].evaluation_adapter().prepare_cameras()
    with camera_contracts.use(args.task):
        contract = camera_contracts.current()
        main_hwc = contract["cameras"]["main"]["image_hwc"]
        render_resolution = (int(main_hwc[0]), int(main_hwc[1]))

        env = CONFIG_MAPPING[args.task]().get_environment(
            policy_mode=True,
            render_mode="rgb_array",
            render_resolution=render_resolution,
            image_obs=True,
            headless=args.headless,
            randomize=args.randomize,
        )

        dispatcher = MainThreadDispatcher()
        session = HandsOnSession(
            env,
            task=args.task,
            seed=args.seed,
            robot_id=args.robot_id,
            with_depth=args.with_depth,
            rectify_front=args.rectify_front,
        )
        server = build_stator_server(session, dispatcher, enable_shm=args.enable_shm)

        def _handle_signal(signum: int, _frame: object) -> None:
            del signum
            session.request_stop()
            dispatcher.stop()

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        bind = f"{args.host}:{args.port}"
        try:
            bound_addr = server.start(bind)
            status = session.status()
            print(
                f"handson-stator-serve listening on {bound_addr} "
                f"(task={status.task}, seed={status.seed}, prompt={status.prompt!r})",
                flush=True,
            )
            dispatcher.run_forever()
        finally:
            server.stop(grace_s=2.0)
            session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
