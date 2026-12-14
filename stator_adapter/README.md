# HandsOn Stator Adapter

Zero-ROS `stator.api.v1` gRPC server wrapping `TsinghuaC3I/HandsOn` Isaac Sim environments so `stator-agent` RUA workflows run without modifying HandsOn or `stator-agent`.

## Installation

Inside the HandsOn Isaac Sim 5.1 Python 3.11 environment (after installing `handson`):

```bash
python -m pip install \
  --extra-index-url https://pypi.litchibot.top/simple \
  -e ./stator_adapter
```

If installing `stator-*` directly from a local `stator` checkout on branch `feat/python311-compat`:

```bash
python -m pip install \
  -e ../stator/packages/stator-api \
  -e ../stator/packages/stator-core \
  -e ../stator/packages/stator-server \
  -e ./stator_adapter
```

## Quick start

Launch one Isaac Sim task on the simulator machine:

```bash
handson-stator-serve \
  --task t24_place_ball_in_bowl \
  --seed 0 \
  --host 127.0.0.1 \
  --port 50051 \
  --headless
```

List all 66 tasks:

```bash
handson-stator-serve --list-tasks
```

Connect from `stator-agent` (in its own Python 3.12+ `uv` environment) using [configs/stator_agent_handson.yaml](configs/stator_agent_handson.yaml) with `base_frame: world`.

## Exposed contract

- **Motion groups** (30 Hz EEF52):
  - `right_arm` (`base_frame=world`, `tip_frame=right_palm_link`, Cartesian `move_ptp` / `move_lin` / `servo_pose` / `servo_cartesian_chunk`)
  - `left_arm` (`base_frame=world`, `tip_frame=left_palm_link`, Cartesian `move_ptp` / `move_lin` / `servo_pose` / `servo_cartesian_chunk`)
  - `right_hand` (20 Wuji joints in `rad`, `move_ptp` / `move_trajectory` / `servo_joint` / `servo_joint_chunk`)
  - `left_hand` (20 Wuji joints in `rad`, `move_ptp` / `move_trajectory` / `servo_joint` / `servo_joint_chunk`)
- **Sensors**:
  - RGB (`rgb8`): `front`, `wrist_left`, `wrist_right`
  - Depth (`32FC1`, meters, `NaN` for invalid, when `--with-depth` is active): `front_depth`, `wrist_left_depth`, `wrist_right_depth`
  - `--rectify-front` (default on) undistorts both `front` RGB (`INTER_LINEAR`) and `front_depth` (`INTER_NEAREST`) to a zero-distortion pinhole matrix so `stator-agent` 3D unprojection works without distortion handling.
- **Plane 1 `ToolService` tools**:
  - `tf.lookup` (read-only): returns OpenCV optical frames (`T_world_cam_optical = T_world_cam_opengl @ diag(1, -1, -1, 1)`) and palm poses in `world`.
  - `sim.reset` (requires `body` lease): resets the episode and returns task `prompt` and status.
  - `sim.status` (read-only): returns `env_step`, `max_steps`, `terminated`, `truncated`, `success`, and `terminal_reason`.

## Notes

- Isaac Sim keeps process-wide Kit state. Reuse `sim.reset` for repeated trials of the same task, and launch a fresh `handson-stator-serve` process when switching tasks or running formal episodes.
- Simulation steps only when motion commands arrive; physics stays paused while the RUA LLM/VLM reasons.
