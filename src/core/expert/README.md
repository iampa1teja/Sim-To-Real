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

Two-arm handover in Isaac: a cube cannot be shared by two top-down jaw pairs (the jaw of the giver is in the receiver's
way, and a cube gripped by one pair creeps out toward the fingertips at about 1 mm per 10 frames). The fixture
`fx2_handover` therefore hands over a light bar: each arm grasps one end from above (`object_offset_m` on
`approach`/`grasp`/`reach`/`hold`: an offset in the target's own yaw frame; `yaw` on `grasp` fixes the jaw azimuth), the
giver lets go with `release_gap_m` (a small opening) and retreats. Sim findings that shaped it: a held arm keeps its
jaw command when the guard yields; the bar stays low (it pivots about one end when carried high); the receiver's
grasp needs about 30 dwell steps before the giver may leave.
Tests: `tests/core/expert/`.
