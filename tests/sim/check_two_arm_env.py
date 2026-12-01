"""Isaac checks of the multi-arm scene env (V5 R-6, R-7, R-8 sim part). Run inside s2r-sim:

    s2r-entrypoint python tests/sim/check_two_arm_env.py            # every scenario, one Isaac process each
    s2r-entrypoint python tests/sim/check_two_arm_env.py --scenario two_arm   # one scenario in this process

``two_arm``: scenes/two_arm_table + a generic task variant with a 2 cm cube (fixture fx2_handover): two
articulations, three cameras with images, action 12, per-arm policy terms, both arms at home after reset, and an
object held by the right arm sets only the right arm's signals.
``rpd``: scenes/rpd_meeting_room + pick_place_cube teleop: action 6, every v4 entity name unchanged.
Each scenario needs its own process (the scene and task are chosen by environment variables at import time).
The summary is printed as ``SUMMARY {json}`` and the exit code is 0 only when every check passed.
"""

import argparse
import math
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCENARIOS = ("two_arm", "rpd")
HOME_TOLERANCE_RAD = 1e-3
HOLD_STEPS = 60
HOLD_PINNED_STEPS = 20


def scenario_environment(name):
    if name == "two_arm":
        return {"S2R_ARM": "so101", "S2R_SCENE": "two_arm_table", "S2R_TASK": "fx2_hold_cube",
                "S2R_TASKS_DIR": str(REPO / "tests/fixtures/tasks/two_arm")}
    return {"S2R_ARM": "so101", "S2R_SCENE": "rpd_meeting_room", "S2R_TASK": "pick_place_cube"}


def run_all():
    results = {}
    for name in SCENARIOS:
        env = {**os.environ, **scenario_environment(name),
               "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO), os.environ.get("PYTHONPATH", "")])}
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--scenario", name],
                              env=env, text=True, capture_output=True)
        sys.stdout.write(done.stdout[-6000:])
        sys.stderr.write(done.stderr[-3000:])
        line = next((ln for ln in reversed(done.stdout.splitlines()) if ln.startswith("SUMMARY ")), None)
        results[name] = json.loads(line[8:]) if line else {"crashed": True, "returncode": done.returncode}
    print("ALL " + json.dumps(results))
    return 0 if all(r.get("passed") for r in results.values()) else 1


class Checks:
    def __init__(self):
        self.results = {}

    def check(self, name, ok, detail=""):
        self.results[name] = {"ok": bool(ok), "detail": str(detail)}
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)

    @property
    def passed(self):
        return bool(self.results) and all(r["ok"] for r in self.results.values())


def build_env(name):
    import gymnasium as gym
    import sim.envs as envs
    from isaaclab_tasks.utils import parse_env_cfg

    if name == "rpd":
        env_id = envs.TASK.gym_id("teleop")
    else:
        from core.tasks.loader import resolve
        scene_entry = envs.scene_entry_point()
        task = envs.TASK

        def build_env_cfg():
            cfg = resolve(scene_entry)()
            resolve("sim.envs.generic_task_cfg:apply_generate")(cfg, task)
            return cfg

        env_id = "S2R-check-two-arm"
        envs._register(env_id, build_env_cfg)
    cfg = parse_env_cfg(env_id, device="cuda:0", num_envs=1, use_fabric=True)
    return gym.make(env_id, cfg=cfg)


def arm_joint_ids(robot, arm):
    ids, names = robot.find_joints(list(arm.joint_names), preserve_order=True)
    return ids


def check_images(checks, layout, obs, scene):
    from sim.envs.mdp import as_torch

    for camera in layout.cameras:
        table = camera.table
        image = as_torch(scene[camera.entity].data.output["rgb"])
        shape = tuple(image.shape[1:3])
        checks.check(f"camera {camera.entity} image {shape}", shape == (table["height"], table["width"]) and
                     float(image[..., :3].float().std()) > 0.0, f"expected {(table['height'], table['width'])}")
        term = obs["visual"][f"rgb_{camera.name}"]
        checks.check(f"visual obs rgb_{camera.name}", tuple(term.shape[1:3]) == (table["height"], table["width"]))


def run_two_arm(checks, env):
    import torch
    from core.arms.spec import load_arm_spec
    from sim.envs.mdp import arm_contact_signals, as_torch

    raw = env.unwrapped
    layout = raw.cfg.arm_layout
    scene = raw.scene
    obs, _ = env.reset()
    left, right = layout.arms
    articulations = sorted(scene.articulations.keys())
    checks.check("two articulations", articulations == ["left_robot", "right_robot"], articulations)
    cameras = sorted(name for name in scene.sensors if name.startswith("camera_"))
    checks.check("three cameras", cameras == sorted(layout.camera_entities) and len(cameras) == 3, cameras)
    checks.check("action space 12", env.action_space.shape[-1] == 12 and raw.action_manager.total_action_dim == 12,
                 (env.action_space.shape, raw.action_manager.active_terms))
    checks.check("action terms in scene order", list(raw.action_manager.active_terms) == list(layout.action_terms),
                 raw.action_manager.active_terms)
    policy = obs["policy"]
    wanted = [name for arm in layout.arms for name in (arm.obs_joint_pos, arm.obs_joint_pos_rel, arm.obs_ee_frame_state)]
    checks.check("policy obs per arm", all(name in policy for name in wanted) and "joint_pos_obs" not in policy,
                 sorted(policy))
    checks.check("policy joint obs width", all(policy[arm.obs_joint_pos].shape[-1] == 6 for arm in layout.arms))
    home_action = torch.cat([
        torch.tensor([[arm.instance.home_joints[name] for name in arm.joint_names]], device=raw.device)
        for arm in layout.arms], dim=-1).float()
    obs, *_ = env.step(home_action)
    check_images(checks, layout, obs, scene)

    # R-8: both arms at home after a reset (and after moving them away first).
    env.step(home_action + 0.3)
    env.reset()
    for arm in layout.arms:
        robot = scene[arm.entity]
        q = as_torch(robot.data.joint_pos)[0, arm_joint_ids(robot, arm)]
        home = torch.tensor([arm.instance.home_joints[name] for name in arm.joint_names], device=q.device, dtype=q.dtype)
        error = float((q - home).abs().max())
        checks.check(f"{arm.id} arm at home after reset", error < HOME_TOLERANCE_RAD, f"max error {error:.2e} rad")

    # R-7: a cube between the right arm's open jaws, closed on by the right gripper only.
    spec = load_arm_spec(right.type)[0]
    jaw = right.joint_names.index(spec["gripper"]["joint"])
    closed, opened = float(spec["gripper"]["closed_rad"]), float(spec["gripper"]["open_rad"])
    tcp = torch.tensor(spec["kinematics"]["tcp_position_m"], device=raw.device, dtype=torch.float32)
    robot = scene[right.entity]
    ee_id = robot.find_bodies(right.ee_link)[0][0]
    target = home_action.clone()
    target[0, 6 + jaw] = opened
    for _ in range(30):
        env.step(target)
    import isaaclab.utils.math as math_utils
    ee_pos = as_torch(robot.data.body_link_pos_w)[:, ee_id]
    ee_quat = as_torch(robot.data.body_link_quat_w)[:, ee_id]
    from core.tasks.loader import load_task
    held_name = next(iter(load_task().spec.objects))  # the fixture's held object (a bar since the handover redesign)
    held = load_task().spec.objects[held_name]
    cube = scene[held_name]
    ids = torch.zeros(1, dtype=torch.long, device=raw.device)

    def put_cube_between_jaws():
        pos = as_torch(robot.data.body_link_pos_w)[:, ee_id]
        quat = as_torch(robot.data.body_link_quat_w)[:, ee_id]
        grip = pos + math_utils.quat_apply(quat, tcp.unsqueeze(0))
        # Hold the object near one end like the handover: its long axis (local x) along the approach axis,
        # out past the fingertips, so the jaws close on its 2 cm cross-section.
        size = [float(v) for v in (held.size or (0.0, 0.0, 0.0))]
        reach = max(size[0] / 2.0 - 0.02, 0.0)
        approach = torch.tensor(spec["kinematics"]["approach_axis"], device=raw.device, dtype=torch.float32)
        along = math_utils.quat_from_angle_axis(torch.tensor([math.pi / 2], device=raw.device),
                                                torch.tensor([[0.0, 1.0, 0.0]], device=raw.device))
        obj_quat = math_utils.quat_mul(quat, along)
        centre = grip + math_utils.quat_apply(quat, (approach * reach).unsqueeze(0))
        cube.write_root_pose_to_sim_index(root_pose=torch.cat([centre, obj_quat], dim=-1), env_ids=ids)
        cube.write_root_velocity_to_sim_index(root_velocity=centre.new_zeros((1, 6)), env_ids=ids)
        return centre

    centre = put_cube_between_jaws()
    signals = {}
    target[0, 6 + jaw] = closed
    print(f"[DIAG] right ee {ee_pos[0].tolist()} tcp/cube start {centre[0].tolist()}", flush=True)
    for step in range(HOLD_STEPS):
        if step < HOLD_PINNED_STEPS:  # the home pose is above the table: keep the cube at the jaws while they close
            put_cube_between_jaws()
        env.step(target)
        if step % 10 == 0:
            forces = {n: float(as_torch(scene[n].data.force_matrix_w).norm(dim=-1).max())
                      for n in (right.contact_grasp, right.contact_fixed)}
            print(f"[DIAG] step {step} cube {as_torch(cube.data.root_pos_w)[0].tolist()} forces {forces} "
                  f"jaw {float(as_torch(robot.data.joint_pos)[0, robot.find_joints(right.joint_names[jaw])[0][0]]):.3f}",
                  flush=True)
        signals = {k: bool(v[0]) for k, v in {**arm_contact_signals(raw, left), **arm_contact_signals(raw, right)}.items()}
    cube_z = float(as_torch(cube.data.root_pos_w)[0, 2])
    checks.check("right arm holds: right signals set", signals[right.holding_signal] and signals[right.grasped_signal],
                 signals)
    checks.check("right arm holds: left signals clear", not signals[left.holding_signal] and not signals[left.grasped_signal],
                 signals)
    held_reach = max(float((held.size or (0.0,))[0]) / 2.0 - 0.02, 0.0)  # object centre sits this far past the grip
    checks.check("cube still near the right gripper",
                 float((as_torch(cube.data.root_pos_w)[0] - as_torch(robot.data.body_link_pos_w)[0, ee_id]).norm())
                 < 0.12 + held_reach,
                 f"cube z {cube_z:.3f}")


def run_rpd(checks, env):
    raw = env.unwrapped
    layout = raw.cfg.arm_layout
    scene = raw.scene
    import torch
    from sim.envs.mdp import as_torch
    obs, _ = env.reset()
    robot = scene["robot"]
    arm = layout.primary
    q = as_torch(robot.data.joint_pos)[0, arm_joint_ids(robot, arm)]
    home = torch.tensor([arm.instance.home_joints[n] for n in arm.joint_names], device=q.device, dtype=q.dtype)
    checks.check("arm at home after reset", float((q - home).abs().max()) < HOME_TOLERANCE_RAD)
    checks.check("robot prim path", raw.scene.cfg.robot.prim_path.endswith("/Robot"), raw.scene.cfg.robot.prim_path)
    home = torch.tensor([[layout.primary.instance.home_joints[n] for n in layout.primary.joint_names]],
                        device=raw.device, dtype=torch.float32)
    obs, *_ = env.step(home)
    checks.check("action space 6", env.action_space.shape[-1] == 6, env.action_space.shape)
    checks.check("action term unchanged", list(raw.action_manager.active_terms) == ["joint_positions"],
                 raw.action_manager.active_terms)
    checks.check("articulation named robot", list(scene.articulations) == ["robot"], list(scene.articulations))
    sensors = set(scene.sensors)
    expected = {"camera_realsense_rgb", "realsense_depth", "camera_wrist_cam", "contact_grasp"}
    checks.check("v4 sensor names", expected <= sensors and not any(s.startswith(("main_", "left_")) for s in sensors),
                 sorted(sensors))
    policy = obs["policy"]
    checks.check("v4 policy obs names", {"joint_pos_obs", "joint_pos_rel", "ee_frame_state"} <= set(policy), sorted(policy))
    check_images(checks, layout, obs, scene)


def run_one(name):
    os.environ.update(scenario_environment(name))
    checks, app, env = Checks(), None, None
    try:
        from isaaclab.app import AppLauncher
        from sim.app import rendering_kit_args

        app = AppLauncher(headless=True, enable_cameras=True, kit_args=rendering_kit_args()).app
        env = build_env(name)
        (run_two_arm if name == "two_arm" else run_rpd)(checks, env)
    except Exception:  # noqa: BLE001 - reported in the summary
        traceback.print_exc()
        checks.check("scenario ran without an exception", False, traceback.format_exc().splitlines()[-1])
    # Printed before the app closes: closing Kit can end the process without returning here.
    print("SUMMARY " + json.dumps({"scenario": name, "passed": checks.passed, "checks": checks.results}), flush=True)
    try:
        if env is not None:
            env.close()
    finally:
        if app is not None:
            app.close()
    return 0 if checks.passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS)
    args = parser.parse_args()
    return run_one(args.scenario) if args.scenario else run_all()


if __name__ == "__main__":
    sys.exit(main())
