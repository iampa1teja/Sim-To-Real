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

Known limitation: the CPU expert completes the two-arm handover; it does not yet succeed in Isaac physics.
Tests: `tests/core/expert/`.
