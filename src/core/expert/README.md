# core/expert

The scripted expert that generates episodes. Its program is data: `[task.expert] steps` in `task.toml`.
Joint names and arm facts come from `arm.toml`, never from code. Pure numpy.

- `skills.py`: the skills a step can use (reach, grasp, lift, place, `hold`, `handover`, ...).
- `program.py`: validates a program before an episode starts.
- `machine.py`: one arm's closed-loop state machine. Damped-least-squares IK (`core/arms/kinematics.py`) gives
  absolute joint targets, clamped to limits, so the recorded action is the executed action.
- `multi.py`: the expert for scenes with several arms.
  - One single-arm expert per arm, each with its own kinematic chain and base pose in the scene frame, so object
    and point targets use one frame for every arm.
  - A step has `arm = "@role"` (default: the first arm). Steps of different arms run at the same time.
  - A step waits, its arm held still, until the stages its stage depends on (`after` in `[task.stage_graph]`)
    are satisfied. This is the sync point.
  - Every arm's command goes through the guard, and interventions are logged in `info`.
- `guard.py`: `InterArmGuard`, configured by `[task.expert.guard]` or a scene default.
  - Each arm is a set of spheres on its link origins and the TCP. If a commanded move would bring two arms
    closer than `min_distance_m` (and is worse than now), the lower-priority arm is held for that step.
  - Shared zones are boxes in the scene frame. The first arm whose TCP enters owns the zone until it leaves;
    others are held at the boundary.
  - During a handover the hand-to-hand pairs are ignored and zone locks are not enforced.

Two-arm handover in Isaac: a 2 cm cube cannot be shared by two top-down jaw pairs, and a cube gripped by one pair
creeps out toward the fingertips. The fixture `fx2_handover` hands over a light 20 cm bar: each arm grasps one end
from above (`object_offset_m`, an offset in the target's own yaw frame; hands 16 cm apart, so the grippers never touch),
the giver waits 20 steps after the receiver holds, opens only to `release_gap_m` and retreats (`retreat` takes `tol_m`).
A yielding arm keeps its jaw command. Arm-to-arm contact is measured by physics contact sensors
(`<id>_contact_arms`, filtered to the other arm); the guard's sphere model only predicts it.
Tests: `tests/core/expert/`.
