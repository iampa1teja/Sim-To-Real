"""Per-arm lookups for mdp terms: the scene layout stored on the env cfg, the scene-frame arm, held signals."""

import torch

# A scene with no layout on its cfg (the arm-only base env, old pickles) is the v4 one-arm scene.
DEFAULT_ENTITY = "robot"


def scene_layout(env):
    """The ``SceneLayout`` of the env's cfg, or None for an env built without one."""
    return getattr(env.cfg, "arm_layout", None)


def primary_entity(env) -> str:
    """Scene entity of the first arm: its base link frame is the scene frame."""
    layout = scene_layout(env)
    return layout.scene_frame_entity if layout is not None else DEFAULT_ENTITY


def primary_robot(env):
    """The first arm's articulation."""
    return env.scene[primary_entity(env)]


def primary_arm_type(env, fallback=None):
    """Arm type (arms/<type>) of the first arm; ``fallback`` when the env has no layout."""
    layout = scene_layout(env)
    return layout.primary.type if layout is not None else fallback


def _pressed(env, sensor_name, threshold):
    """Per env and filtered object: is the sensor's body pressed by that object harder than ``threshold``."""
    from sim.envs.mdp.obs import as_torch

    forces = as_torch(env.scene[sensor_name].data.force_matrix_w)  # (envs, bodies, filtered objects, 3)
    return (torch.linalg.vector_norm(forces, dim=-1) > threshold).any(dim=1)


def arm_contact_signals(env, arm, threshold: float = 0.05) -> dict:
    """Per-env bool tensors ``{holding@<id>: .., grasped@<id>: ..}`` from one arm's own jaw sensors.

    ``holding``: the fixed and the moving jaw both press the same object (the two sensors share their object
    filters). ``grasped``: the moving jaw presses any object. Only this arm's sensors are read, so an object
    held by the other arm sets nothing here.
    """
    moving = _pressed(env, arm.contact_grasp, threshold)
    fixed = _pressed(env, arm.contact_fixed, threshold)
    return {arm.holding_signal: (moving & fixed).any(dim=-1), arm.grasped_signal: moving.any(dim=-1)}


def contact_signals(env, threshold: float = 0.05) -> dict:
    """``arm_contact_signals`` of every arm in the env's layout, merged."""
    layout = scene_layout(env)
    signals = {}
    for arm in (layout.arms if layout is not None else ()):
        signals.update(arm_contact_signals(env, arm, threshold))
    return signals


# Arm-to-arm contact: a frame counts when the force between the two arms' link bodies exceeds this [N].
ARM_CONTACT_FORCE_N = 0.05


def arm_arm_contact(env, threshold: float = ARM_CONTACT_FORCE_N):
    """Per-env bool tensor: some arm presses another arm's link bodies harder than ``threshold`` (physics contact).

    Reads each arm's ``contact_arms`` sensor (its bodies filtered to the other arms' bodies); ``None`` when the
    scene has a single arm or no such sensors.
    """
    layout = scene_layout(env)
    if layout is None or not layout.multi or any(arm.contact_arms not in env.scene.sensors for arm in layout.arms):
        return None
    return torch.stack([_pressed(env, arm.contact_arms, threshold).any(dim=-1) for arm in layout.arms]).any(dim=0)
