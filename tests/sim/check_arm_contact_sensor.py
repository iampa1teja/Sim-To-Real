"""Positive control of the arm-to-arm physics contact sensors (V5 R-10 sim). Run inside s2r-sim:

    s2r-entrypoint python tests/sim/check_arm_contact_sensor.py

Builds scenes/two_arm_table (fixture task fx2_handover) and reads ``mdp.arms.arm_arm_contact`` (the ``contact_arms``
sensors: each arm's link bodies filtered to the other arms' link bodies):

* negative control: both arms hold the home pose -> 0 contact frames;
* positive control: both TCPs are driven to the same point on purpose (joint targets from IK, ramped) -> contact frames > 0.

The summary is printed as ``SUMMARY {json}``; the exit code is 0 only when both controls behave.
"""

import json
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_two_arm_env as base  # noqa: E402

RAMP_STEPS = 90
HOLD_STEPS = 30
HOME_STEPS = 60
# Scene frame (the first arm's base frame): the point where the handover fixture's two hands meet, above the table.
MEETING_POINT_M = (-0.095, -0.20, 0.07)


def run(checks, env):
    import numpy as np
    import torch
    from core.arms.kinematics import IKWeights, KinematicChain
    from core.scenes import load_scene
    from core.tasks.base import Pose
    from sim.envs.mdp import arm_arm_contact, as_torch

    raw = env.unwrapped
    layout = raw.cfg.arm_layout
    scene = load_scene()
    env.reset()
    checks.check("a contact_arms sensor per arm", all(arm.contact_arms in raw.scene.sensors for arm in layout.arms),
                 sorted(n for n in raw.scene.sensors if "contact_arms" in n))
    home = [[arm.instance.home_joints[n] for n in arm.joint_names] for arm in layout.arms]
    home_action = torch.tensor([sum(home, [])], device=raw.device, dtype=torch.float32)

    def force():
        values = []
        for arm in layout.arms:
            matrix = as_torch(raw.scene[arm.contact_arms].data.force_matrix_w)
            values.append(float(torch.linalg.vector_norm(matrix, dim=-1).max()))
        return max(values)

    frames, peak = 0, 0.0
    for _ in range(HOME_STEPS):
        env.step(home_action)
        touching = arm_arm_contact(raw)
        frames += int(bool(touching.reshape(-1)[0].item()))
        peak = max(peak, force())
    checks.check("home pose: 0 arm-arm contact frames", frames == 0, f"{frames} frames, peak force {peak:.4f} N")

    chains = [KinematicChain.for_arm_instance(scene, arm.id) for arm in layout.arms]
    q_home = [np.array(h, dtype=float) for h in home]
    tcps = [chain.fk_pose(q) for chain, q in zip(chains, q_home)]
    middle = MEETING_POINT_M
    goals = []
    for chain, q, tcp in zip(chains, q_home, tcps):
        result = chain.ik(Pose(tuple(float(v) for v in middle), tcp.quat_xyzw), q, weights=IKWeights(position=1.0, axis=0.0, roll=0.0),
                           tol_rot_rad=3.2)
        goals.append(result.q)
        print(f"[DIAG] ik to {middle}: success {result.success} pos err {result.position_error_m:.4f}", flush=True)
    checks.check("IK reached the shared point", all(np.linalg.norm(np.array(c.fk_pose(g).position) - middle) < 0.02
                                                    for c, g in zip(chains, goals)), f"point {middle}")
    frames, peak = 0, 0.0
    for step in range(RAMP_STEPS + HOLD_STEPS):
        s = min(1.0, (step + 1) / RAMP_STEPS)
        target = torch.tensor([sum([list(h + s * (g - h)) for h, g in zip(q_home, goals)], [])],
                              device=raw.device, dtype=torch.float32)
        env.step(target)
        touching = arm_arm_contact(raw)
        hit = bool(touching.reshape(-1)[0].item())
        frames += int(hit)
        peak = max(peak, force())
        if step % 15 == 0:
            print(f"[DIAG] step {step} s {s:.2f} contact {hit} peak force {peak:.3f}", flush=True)
    checks.check("arms driven into each other: contact frames > 0", frames > 0, f"{frames} frames, peak force {peak:.3f} N")


def main():
    os.environ.update(base.scenario_environment("two_arm"))
    checks, app, env = base.Checks(), None, None
    try:
        from isaaclab.app import AppLauncher
        from sim.app import rendering_kit_args

        app = AppLauncher(headless=True, enable_cameras=True, kit_args=rendering_kit_args()).app
        env = base.build_env("two_arm")
        run(checks, env)
    except Exception:  # noqa: BLE001 - reported in the summary
        traceback.print_exc()
        checks.check("ran without an exception", False, traceback.format_exc().splitlines()[-1])
    print("SUMMARY " + json.dumps({"passed": checks.passed, "checks": checks.results}), flush=True)
    try:
        if env is not None:
            env.close()
    finally:
        if app is not None:
            app.close()
    return 0 if checks.passed else 1


if __name__ == "__main__":
    sys.exit(main())
