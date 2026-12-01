"""Isaac environment and recorder adapters for the CPU generation protocols."""

from pathlib import Path as _Path

import numpy as _np

from core.arms.spec import load_arm_spec as _load_arm_spec
from core.generate.errors import EnvError as _EnvError
from core.generate.labels import label_columns as _label_columns
from core.generate.protocols import ExpertObs as _ExpertObs, ObjectState as _ObjectState
from core.tasks.base import Pose as _Pose, episode_objects as _episode_objects


class RecorderEpisodeWriter:
    def __init__(self, recorder):
        self._recorder = recorder
        self.root = _Path(recorder.dataset_root)

    def episode_count(self):
        return len(self.episode_lengths())

    def episode_lengths(self):
        return self._recorder.episode_lengths()

    def add_frame(self, action_raw, state_raw, images, task, labels):
        frame = self._recorder.make_sim_frame(action_raw, state_raw, images, extra=_label_columns(labels))
        frame["task"] = task
        self._recorder.add_frame(frame)

    def discard_episode(self):
        self._recorder.clear_episode_buffer()

    def save_episode(self):
        return self._recorder.save_episode()

    def finalize(self):
        self._recorder.finalize()


class IsaacGenEnv:
    def __init__(self, env, task, *, arm, mapping, chain, gripper, cameras, palette_rgb):
        from sim.envs.mdp.objects import generation_assets
        from sim.envs.mdp.resets import as_torch
        self._env, self._raw = env, env.unwrapped
        self._task, self._arm, self._mapping = task, arm, mapping
        self._chain, self._grip = chain, gripper
        self._cameras, self._palette = dict(cameras), dict(palette_rgb)
        self.fps = round(1/self._raw.step_dt)
        spec = _load_arm_spec(arm)[0]
        self.joint_names = tuple(spec["joints"]["names"])
        self.camera_names = tuple(cameras)
        self._robot = self._raw.scene["robot"]
        self._raw._generation_arm = arm
        self._physical_assets = tuple(asset for variants in generation_assets(task.spec).values() for asset in variants)
        self._joint_ids, found = self._robot.find_joints(list(self.joint_names), preserve_order=True)
        if tuple(found) != self.joint_names:
            raise _EnvError("Articulation joint order does not match arm.toml")
        term = self._raw.action_manager.get_term("joint_positions")
        def array(value):
            if hasattr(value, "torch") or hasattr(value, "detach"):
                return as_torch(value).detach().cpu().numpy()
            return _np.asarray(value)
        if not _np.allclose(array(term._scale), 1.) or not _np.allclose(array(term._offset), 0.):
            raise _EnvError("Generation requires absolute joint targets with scale 1 and offset 0")
        term_ids = getattr(term, "_joint_ids", slice(None))
        if isinstance(term_ids, slice):
            term_ids = list(range(len(self._robot.joint_names)))[term_ids]
        self._action_columns = [list(term_ids).index(i) for i in self._joint_ids]
        self._action_dim = len(term_ids)
        self._frame = 0

    def _target_tensor(self, q):
        import torch
        from sim.envs.mdp.resets import as_torch
        dtype = as_torch(self._robot.data.joint_pos).dtype
        target = torch.zeros((1, self._action_dim), device=self._raw.device, dtype=dtype)
        target[:, self._action_columns] = torch.as_tensor(_np.array(q, copy=True), device=self._raw.device, dtype=dtype)
        return target

    def reset(self, spec):
        import torch
        from sim.envs.mdp.objects import (park_all, select_generation_assets, set_object_color,
                                          set_object_physics, set_object_pose_base)
        from sim.envs.mdp.resets import as_torch
        if set(spec.objects)-self._task.spec.objects.keys() or len(spec.initial_q) != len(self.joint_names):
            raise _EnvError("Spec objects or joint count do not match the environment")
        if self._raw.num_envs != 1:
            raise _EnvError("Generation requires one environment")
        self._spec, self._frame, self._ever_grasped = spec, 0, False
        self._grasp_contact_frame = -5
        self._object_contact_frames = {}
        self._placed_run, self._previous_run, self._signal_frame = 0, 0, None
        self._assets = select_generation_assets(self._task.spec, {name: state.size for name, state in spec.objects.items()})
        self._raw._generation_object_assets = self._assets
        self._env.reset()
        park_all(self._raw, self._physical_assets)
        for name, state in spec.objects.items():
            if state.active:
                asset = self._assets[name]
                set_object_pose_base(self._raw, asset, state.pose)
                if state.color is not None:
                    set_object_color(self._raw, asset, self._palette[state.color])
                set_object_physics(self._raw, asset, spec.physics.get(name, {}))
        ids = self._write_initial_q(spec.initial_q)
        # Contact trackers must take their rest height from the sampled poses,
        # after reset events have parked objects and generation has placed them.
        if "reset_tracking" in self._raw.event_manager.active_terms.get("reset", ()):
            tracking = self._raw.event_manager.get_term_cfg("reset_tracking")
            tracking.func(self._raw, ids, **tracking.params)
        if spec.held_object is not None:
            name = spec.held_object
            obj = _episode_objects(self._task.spec, spec)[name]
            dims = obj.size if obj.size is not None else obj.params["size_outer"]
            obs = self.observe()
            point = list(obs.tcp.position)
            if obj.size is None and obj.params.get("origin") == "bottom":
                point[2] -= dims[2]/2
            self.set_object_pose(name, _Pose(tuple(point), obs.tcp.quat_xyzw))
            close = _np.array(spec.initial_q)
            close[self._grip.index] = self._grip.closed_rad
            for _ in range(8):
                self._env.step(self._target_tensor(close))
            self._frame = 0
        return self.observe()

    def _write_initial_q(self, initial_q):
        """Put the arm at ``initial_q`` at rest; returns the env-id tensor the reset terms need."""
        import torch
        from sim.envs.mdp.resets import as_torch
        q = torch.as_tensor(initial_q, device=self._raw.device, dtype=as_torch(self._robot.data.joint_pos).dtype).reshape(1, -1)
        ids = torch.zeros(1, device=self._raw.device, dtype=torch.long)
        self._robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q), joint_ids=self._joint_ids, env_ids=ids)
        self._robot.set_joint_position_target_index(target=q, joint_ids=self._joint_ids, env_ids=ids)
        self._raw.scene.write_data_to_sim()
        self._raw.sim.forward()
        self._raw.scene.update(self._raw.physics_dt)
        actual = as_torch(self._robot.data.joint_pos)[:, self._joint_ids]
        velocity = as_torch(self._robot.data.joint_vel)[:, self._joint_ids]
        if not torch.allclose(actual, q, atol=1e-4, rtol=0) or not torch.all(torch.abs(velocity) < 1e-4):
            raise _EnvError("The simulated arm did not initialize at rest at its sampled pose")
        return ids

    def step(self, q_target):
        self._env.step(self._target_tensor(q_target))
        self._frame += 1
        return self.observe()

    def observe(self):
        from sim.envs.mdp.objects import object_poses_in_base
        from sim.envs.mdp.resets import as_torch
        observations = self._raw.observation_manager.compute()
        ee = as_torch(observations["policy"]["ee_frame_state"])[0].detach().cpu().numpy()
        ee = _Pose(tuple(float(v) for v in ee[:3]), tuple(float(v) for v in ee[3:]))
        q = as_torch(self._robot.data.joint_pos)[0, self._joint_ids].detach().cpu().numpy().astype(_np.float64)
        tcp = self._chain.tcp_from_ee(ee)
        gap = self._grip.gap_from_angle(float(q[self._grip.index]))
        poses = object_poses_in_base(self._raw, self._assets.values())
        objects = {name: _ObjectState(poses[asset], state.active, state.color, state.size)
                   for name, asset in self._assets.items()
                   if (state := self._spec.objects.get(name)) is not None}
        group = observations.get("subtask_terms")
        signals = {} if group is None else {name: bool(as_torch(value).reshape(-1)[0].item()) for name, value in group.items()}
        checks = self._task.spec.raw.get("checks", {})
        if self._spec.mode is not None:
            active = {name: state for name, state in objects.items() if state.active}
            for name, state in active.items():
                asset = self._assets[name]
                if all(self._has_contact(f"contact_{side}_{asset}", 0.05) for side in ("fixed", "moving")):
                    self._object_contact_frames[name] = self._frame
                recent = self._frame - self._object_contact_frames.get(name, -5) <= 4
                signals[f"held:{name}"] = bool(recent and gap < 0.05
                                              and _np.linalg.norm(_np.subtract(tcp.position, state.pose.position)) < 0.04)
        if checks.get("touched", {}).get("contact_signal") == "touch_contact":
            signals["touch_contact"] = any(self._has_contact(name, 0.1) for name in ("contact_grasp", "contact_touch_fixed"))
        if checks.get("holding", {}).get("contact_signal") == "target_held":
            target = self._spec.roles["target"]
            asset = self._assets[target]
            if all(self._has_contact(f"contact_{side}_{asset}", 0.05) for side in ("fixed", "moving")):
                self._grasp_contact_frame = self._frame
            # A brief solver contact gap can occur while the cube remains between the jaws.
            signals["target_held"] = bool(self._frame - self._grasp_contact_frame <= 4 and gap < 0.05
                                          and _np.linalg.norm(_np.subtract(tcp.position, objects[target].pose.position)) < 0.04)
        if group is not None and "cube_grasped" in signals:
            holding = signals["cube_grasped"]
            placed = signals.get("cube_placed", False)
            self._ever_grasped |= holding
            if self._signal_frame != self._frame:
                self._previous_run, self._signal_frame = self._placed_run, self._frame
            self._placed_run = self._previous_run+1 if placed else 0
            signals.update(holding=holding, grasped=signals.get("cube_grasp_contact", False) or self._ever_grasped,
                           lifted=self._ever_grasped,
                           placed=placed, success=self._placed_run >= self._task.spec.raw.get("success", {}).get("confirm_steps", 25))
        return _ExpertObs(self._frame, q, ee, tcp, gap, objects, signals)

    def _has_contact(self, name, threshold):
        import torch
        from sim.envs.mdp.resets import as_torch

        forces = as_torch(self._raw.scene[name].data.force_matrix_w)
        return bool((torch.linalg.vector_norm(forces, dim=-1) > threshold).any().item())

    def set_object_pose(self, name, pose):
        from sim.envs.mdp.objects import set_object_pose_base
        if name not in self._task.spec.objects:
            raise _EnvError(f"Unknown object: {name}")
        set_object_pose_base(self._raw, self._assets[name], pose)

    def render(self):
        from sim.envs.mdp.resets import as_torch
        self._raw.sim.render()
        images = {}
        for name in self.camera_names:
            camera = self._raw.scene[f"camera_{name}"]
            camera.update(0., force_recompute=True)
            pixels = as_torch(camera.data.output["rgb"])[0, ..., :3]
            response = getattr(camera, "apply_response", None)
            if response is not None:
                pixels = response(pixels.unsqueeze(0))[0]
            images[name] = pixels.detach().cpu().numpy().astype(_np.uint8, copy=True)
        return images

    def close(self):
        self._env.close()


class _ArmIO:
    """One arm of a multi-arm env: its articulation, joint ids, action-term slice and kinematic chain."""

    def __init__(self, raw, layout, chain, gripper, to_scene, offset):
        from sim.envs.mdp.resets import as_torch
        self.layout, self.chain, self.grip, self.to_scene = layout, chain, gripper, to_scene
        self.robot = raw.scene[layout.entity]
        self.joint_ids, found = self.robot.find_joints(list(layout.joint_names), preserve_order=True)
        if tuple(found) != tuple(layout.joint_names):
            raise _EnvError(f"Articulation joint order of arm {layout.id} does not match arm.toml")
        term = raw.action_manager.get_term(layout.action_term)
        scale, shift = (as_torch(v).detach().cpu().numpy() if hasattr(v, "torch") or hasattr(v, "detach") else _np.asarray(v)
                        for v in (term._scale, term._offset))
        if not _np.allclose(scale, 1.) or not _np.allclose(shift, 0.):
            raise _EnvError("Generation requires absolute joint targets with scale 1 and offset 0")
        term_ids = getattr(term, "_joint_ids", slice(None))
        if isinstance(term_ids, slice):
            term_ids = list(range(len(self.robot.joint_names)))[term_ids]
        self.columns = [list(term_ids).index(i) for i in self.joint_ids]
        self.action_dim = len(term_ids)
        self.offset = offset                                    # first action column of this arm
        self.joints = slice(0, 0)                               # set by the env: this arm's slice of q


class IsaacSceneGenEnv(IsaacGenEnv):
    """``IsaacGenEnv`` of a scene with several arms (V5 R-11).

    ``q`` is every arm's joints in scene order (names ``<id>_<usd name>``); an action is the concatenation of the
    arms' action terms in the same order. End-effector and TCP poses are in the scene frame (the first arm's base
    link): each arm's ``ee_frame_state`` is moved there with the arm's base transform. Signals are the per-arm
    ``holding@<id>`` / ``grasped@<id>`` of the jaw contact sensors plus ``holding`` / ``grasped`` for any arm.

    Arm-to-arm contact comes in two measures. ``info["arm_contacts_physics"]`` counts the frames where the
    physics reports a force above ``arm_contact_force_n`` between any link bodies of two different arms (the
    ``contact_arms`` sensors of ``generic_task_cfg.add_arm_contact_sensors``); ``info["arm_contacts"]`` is the
    same number (it is what the sidecar's ``arm_contacts`` records). ``info["arm_overlap_frames"]`` counts the
    frames where the task guard's sphere model overlaps on the simulated joint positions (tool-side hand pairs
    excluded: a handover brings the hands together on purpose), ``info["min_arm_distance_m"]`` is the smallest
    sphere gap since reset.
    """

    def __init__(self, env, task, *, scene, mapping, cameras, palette_rgb, arm_contact_force_n=None):
        from core.arms.gripper import Gripper
        from core.arms.kinematics import KinematicChain
        from core.expert.guard import ArmGeometry, hand_links_of
        from core.scenes.frames import arm_base_transforms
        from sim.envs.mdp.arms import scene_layout
        from sim.envs.mdp.objects import generation_assets
        layout = scene_layout(env.unwrapped)
        if layout is None or not layout.multi:
            raise _EnvError("IsaacSceneGenEnv needs an env built from a scene with several arms")
        self._env, self._raw = env, env.unwrapped
        self._task, self._mapping, self._scene, self._layout = task, mapping, scene, layout
        self._arm = layout.primary.type
        self._cameras, self._palette = dict(cameras), dict(palette_rgb)
        self.fps = round(1/self._raw.step_dt)
        transforms = arm_base_transforms(scene)
        self._arms, offset, start = [], 0, 0
        for arm in layout.arms:
            io = _ArmIO(self._raw, arm, KinematicChain.for_arm_instance(scene, arm.id), Gripper.from_arm(arm.type),
                        transforms[arm.id], offset)
            io.joints = slice(start, start + len(arm.joint_names))
            self._arms.append(io)
            offset, start = offset + io.action_dim, start + len(arm.joint_names)
        self._action_dim = offset
        if self._raw.action_manager.total_action_dim != offset:
            raise _EnvError("The action terms do not add up to the scene's action dimension")
        self.joint_names = tuple(name for arm in layout.arms for name in arm.prefixed_joint_names)
        self.camera_names = tuple(cameras)
        self.arms = tuple((arm.id, arm.type) for arm in layout.arms)
        self._raw._generation_arm = self._arm
        self._physical_assets = tuple(asset for variants in generation_assets(task.spec).values() for asset in variants)
        radius = (task.spec.raw.get("expert", {}).get("guard") or {}).get("link_radius_m", 0.04)
        self._geometry = {io.layout.id: ArmGeometry(io.layout.id, io.chain, radius_m=radius,
                                                    hand_links=hand_links_of(_load_arm_spec(io.layout.type)[0]))
                          for io in self._arms}
        from sim.envs.mdp.arms import ARM_CONTACT_FORCE_N
        self._arm_contact_force_n = ARM_CONTACT_FORCE_N if arm_contact_force_n is None else float(arm_contact_force_n)
        self._frame = 0
        self.info = {}

    def _read_q(self):
        from sim.envs.mdp.resets import as_torch
        return _np.concatenate([as_torch(io.robot.data.joint_pos)[0, io.joint_ids].detach().cpu().numpy().astype(_np.float64)
                                for io in self._arms])

    def _target_tensor(self, q):
        import torch
        from sim.envs.mdp.resets import as_torch
        q = _np.asarray(q, dtype=_np.float64)
        dtype = as_torch(self._arms[0].robot.data.joint_pos).dtype
        target = torch.zeros((1, self._action_dim), device=self._raw.device, dtype=dtype)
        for io in self._arms:
            columns = [io.offset + c for c in io.columns]
            target[:, columns] = torch.as_tensor(_np.array(q[io.joints], copy=True), device=self._raw.device, dtype=dtype)
        return target

    def _write_initial_q(self, initial_q):
        import torch
        from sim.envs.mdp.resets import as_torch
        ids = torch.zeros(1, device=self._raw.device, dtype=torch.long)
        initial = _np.asarray(initial_q, dtype=_np.float64)
        wanted = []
        for io in self._arms:
            dtype = as_torch(io.robot.data.joint_pos).dtype
            q = torch.as_tensor(initial[io.joints], device=self._raw.device, dtype=dtype).reshape(1, -1)
            wanted.append(q)
            io.robot.write_joint_state_to_sim_index(position=q, velocity=torch.zeros_like(q), joint_ids=io.joint_ids, env_ids=ids)
            io.robot.set_joint_position_target_index(target=q, joint_ids=io.joint_ids, env_ids=ids)
        self._raw.scene.write_data_to_sim()
        self._raw.sim.forward()
        self._raw.scene.update(self._raw.physics_dt)
        for io, q in zip(self._arms, wanted):
            actual = as_torch(io.robot.data.joint_pos)[:, io.joint_ids]
            velocity = as_torch(io.robot.data.joint_vel)[:, io.joint_ids]
            if not torch.allclose(actual, q, atol=1e-4, rtol=0) or not torch.all(torch.abs(velocity) < 1e-4):
                raise _EnvError(f"Arm {io.layout.id} did not initialize at rest at its sampled pose")
        return ids

    def reset(self, spec):
        if spec.held_object is not None:
            raise _EnvError("A held object at the start is not supported with several arms")
        self._arm_overlaps, self._arm_physics, self._min_gap = 0, 0, float("inf")
        self._contact_frame = self._physics_frame = -1
        self.info = dict(arm_contacts=0, arm_contacts_physics=0, arm_overlap_frames=0,
                         min_arm_distance_m=float("inf"), arm_distance_m=float("inf"))
        return super().reset(spec)

    def observe(self):
        from core.expert.guard import min_arm_clearance
        from core.generate.multi_env import SceneObs
        from core.scenes.frames import from_arm_frame
        from sim.envs.mdp.arms import arm_arm_contact, contact_signals
        from sim.envs.mdp.objects import object_poses_in_base
        from sim.envs.mdp.resets import as_torch
        observations = self._raw.observation_manager.compute()
        policy = observations["policy"]
        q = self._read_q()
        ees, tcps = {}, {}
        for io in self._arms:
            raw = as_torch(policy[io.layout.obs_ee_frame_state])[0].detach().cpu().numpy()
            if not _np.all(_np.isfinite(raw)):
                raise _EnvError(f"Non-finite end-effector state of arm {io.layout.id} (the simulation became unstable)")
            local = _Pose(tuple(float(v) for v in raw[:3]), tuple(float(v) for v in raw[3:]))
            ees[io.layout.id] = from_arm_frame(self._scene, io.layout.id, local)
            tcps[io.layout.id] = io.chain.tcp_from_ee(ees[io.layout.id])
        first = self._arms[0]
        gap = first.grip.gap_from_angle(float(q[first.joints][first.grip.index]))
        poses = object_poses_in_base(self._raw, self._assets.values())
        objects = {name: _ObjectState(poses[asset], state.active, state.color, state.size)
                   for name, asset in self._assets.items()
                   if (state := self._spec.objects.get(name)) is not None}
        signals = {}
        if all(io.layout.contact_grasp in self._raw.scene.sensors for io in self._arms):
            signals = {name: bool(value.reshape(-1)[0].item()) for name, value in contact_signals(self._raw).items()}
        for io in self._arms:
            signals.setdefault(io.layout.holding_signal, False)
            signals.setdefault(io.layout.grasped_signal, False)
        signals["holding"] = any(signals[io.layout.holding_signal] for io in self._arms)
        signals["grasped"] = any(signals[io.layout.grasped_signal] for io in self._arms)
        q_by_arm = {io.layout.id: q[io.joints] for io in self._arms}
        distance = min_arm_clearance(self._geometry, q_by_arm, ignore_hands=True)[0]
        self._min_gap = min(self._min_gap, distance)
        if distance <= 0.0 and self._contact_frame != self._frame:
            self._arm_overlaps += 1
            self._contact_frame = self._frame
        # frame 0 is the reset observation: no physics step ran at the new pose, the sensors still hold the last step
        touching = arm_arm_contact(self._raw, self._arm_contact_force_n) if self._frame > 0 else None
        if touching is not None and bool(touching.reshape(-1)[0].item()) and self._physics_frame != self._frame:
            self._arm_physics += 1
            self._physics_frame = self._frame
        self.info = dict(arm_contacts=self._arm_physics, arm_contacts_physics=self._arm_physics,
                         arm_overlap_frames=self._arm_overlaps, min_arm_distance_m=float(self._min_gap),
                         arm_distance_m=float(distance))
        return SceneObs(self._frame, q, ees[first.layout.id], tcps[first.layout.id], gap, objects, signals, tcps)
