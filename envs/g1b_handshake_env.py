
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces

import mujoco
import numpy as np


class G1BHandshakeEnv(gym.Env):
    """
    G1-A is fixed in the validated handshake presentation pose.

    G1-B learns:
        1. Approach the presented palm.
        2. Reach and hold the handshake configuration.
        3. Return its right arm to the lowered home pose.

    curriculum_stage=1: learn palm reaching.
    curriculum_stage=2: learn the complete handshake cycle.
    """

    metadata = {"render_modes": ["human"]}

    ARM_JOINTS = [
        "g1b_right_shoulder_pitch_joint",
        "g1b_right_shoulder_roll_joint",
        "g1b_right_shoulder_yaw_joint",
        "g1b_right_elbow_joint",
        "g1b_right_wrist_roll_joint",
        "g1b_right_wrist_pitch_joint",
        "g1b_right_wrist_yaw_joint",
    ]

    A_PALM = "g1a_right_palm_collision"
    B_PALM = "g1b_right_palm_collision"

    # Geometric handshake tolerance.
    CONTACT_EPS = 0.003
    ORIENTATION_LIMIT = 0.35
    MIN_OPPOSITION = 0.80

    HOLD_STEPS = 30
    APPROACH_LIMIT = 350
    MAX_STEPS = 600

    # Explicit G1-B right-arm start/home pose, in ARM_JOINTS order.
    START_POSE_DEG = np.array(
        [36.67, 3.33, 1.25, 15.34, -0.74, -16.39, 0.0],
        dtype=np.float64,
    )
    RETURN_DURATION = 4.0
    RETURN_TOLERANCE = 0.04
    RETURN_VELOCITY_TOLERANCE = 0.15
    RETURN_STABLE_STEPS = 10

    def __init__(
        self,
        render_mode=None,
        frame_skip=10,
        curriculum_stage=2,
    ):
        super().__init__()

        self.root = Path(__file__).resolve().parents[1]

        # --------------------------------------------------
        # MuJoCo model
        # --------------------------------------------------

        self.model = mujoco.MjModel.from_xml_path(
            str(self.root / "scenes/handshake_scene.xml")
        )

        self.data = mujoco.MjData(self.model)

        # --------------------------------------------------
        # Reference configuration
        # --------------------------------------------------

        self.base_qpos = np.load(
            self.root / "scenes/bilateral_ik_left_lowered_v2.npy"
        ).astype(np.float64)

        if self.base_qpos.shape != (self.model.nq,):
            raise ValueError(
                "Reference qpos does not match MuJoCo model"
            )

        # --------------------------------------------------
        # Environment settings
        # --------------------------------------------------

        self.frame_skip = int(frame_skip)
        self.curriculum_stage = curriculum_stage
        self.render_mode = render_mode

        if self.frame_skip <= 0:
            raise ValueError("frame_skip must be positive")

        if curriculum_stage not in (1, 2):
            raise ValueError("curriculum_stage must be 1 or 2")
        # Stage 2 needs enough time for approach, hold and return.
        if curriculum_stage == 2:
            self.APPROACH_LIMIT = 550
            self.MAX_STEPS = 1100

        # --------------------------------------------------
        # G1-B target configuration
        # --------------------------------------------------

        self.target_arm = np.load(
            self.root / "scenes/g1b_handshake_target_candidate.npy"
        ).astype(np.float64)

        if self.target_arm.shape != (7,):
            raise ValueError(
                "Handshake target must have shape (7,)"
            )

        if not np.all(np.isfinite(self.target_arm)):
            raise ValueError(
                "Handshake target contains non-finite values"
            )

        # --------------------------------------------------
        # G1-B controlled joints and actuators
        # --------------------------------------------------

        self.joint_ids = []
        self.qpos_ids = []
        self.dof_ids = []
        self.actuator_ids = []

        for name in self.ARM_JOINTS:

            jid = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            aid = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )

            if jid < 0 or aid < 0:
                raise ValueError(
                    f"Missing actuator/joint: {name}"
                )

            self.joint_ids.append(jid)

            self.qpos_ids.append(
                self.model.jnt_qposadr[jid]
            )

            self.dof_ids.append(
                self.model.jnt_dofadr[jid]
            )

            self.actuator_ids.append(aid)

        self.joint_ids = np.asarray(
            self.joint_ids, dtype=int
        )

        self.qpos_ids = np.asarray(
            self.qpos_ids, dtype=int
        )

        self.dof_ids = np.asarray(
            self.dof_ids, dtype=int
        )

        self.actuator_ids = np.asarray(
            self.actuator_ids, dtype=int
        )

        self.lower = self.model.jnt_range[
            self.joint_ids, 0
        ].copy()

        self.upper = self.model.jnt_range[
            self.joint_ids, 1
        ].copy()

        if (
            np.any(self.target_arm < self.lower)
            or np.any(self.target_arm > self.upper)
        ):
            raise ValueError(
                "Handshake target violates joint limits"
            )

        # --------------------------------------------------
        # Approved G1-A presentation pose
        # --------------------------------------------------

        def get_qpos_address(joint_name):

            jid = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_name,
            )

            if jid < 0:
                raise ValueError(
                    f"Joint not found: {joint_name}"
                )

            return int(self.model.jnt_qposadr[jid])

        a_shoulder_roll = get_qpos_address(
            "g1a_right_shoulder_roll_joint"
        )

        a_wrist_roll = get_qpos_address(
            "g1a_right_wrist_roll_joint"
        )

        # Shoulder roll: -6.5 degrees.
        self.base_qpos[a_shoulder_roll] -= np.deg2rad(6.5)

        # Wrist roll: +30 degrees.
        self.base_qpos[a_wrist_roll] += np.deg2rad(30.0)

        # --------------------------------------------------
        # Home configuration of G1-B
        # --------------------------------------------------

        # Explicit start/home configuration of G1-B.
        self.start_pose = np.deg2rad(self.START_POSE_DEG.copy())

        if np.any(self.start_pose < self.lower) or np.any(self.start_pose > self.upper):
            raise ValueError("Explicit G1-B start pose violates joint limits")

        self.home = self.start_pose.copy()

        # --------------------------------------------------
        # Palm collision geometries
        # --------------------------------------------------

        self.a_geom = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            self.A_PALM,
        )

        self.b_geom = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            self.B_PALM,
        )

        if self.a_geom < 0 or self.b_geom < 0:
            raise ValueError(
                "Palm collision geometry not found"
            )

        # --------------------------------------------------
        # Lock all joints except G1-B right arm
        # --------------------------------------------------

        controlled_qpos = set(
            self.qpos_ids.tolist()
        )

        controlled_dofs = set(
            self.dof_ids.tolist()
        )

        self.locked_qpos_ids = np.array(
            [
                i
                for i in range(self.model.nq)
                if i not in controlled_qpos
            ],
            dtype=int,
        )

        self.locked_dof_ids = np.array(
            [
                i
                for i in range(self.model.nv)
                if i not in controlled_dofs
            ],
            dtype=int,
        )

        # --------------------------------------------------
        # PD controller
        # --------------------------------------------------

        self.kp = np.array(
            [45, 45, 35, 35, 10, 10, 10],
            dtype=np.float64,
        )

        self.kd = np.array(
            [3.5, 3.5, 2.5, 2.5, 0.7, 0.7, 0.7],
            dtype=np.float64,
        )

        self.torque_limit = np.array(
            [25, 25, 25, 25, 25, 5, 5],
            dtype=np.float64,
        )

        # Passive damping for stable MuJoCo arm dynamics.
        self.model.dof_damping[self.dof_ids] = np.array(
            [2.0, 2.0, 1.5, 1.5, 1.0, 1.0, 1.0],
            dtype=np.float64,
        )

        # Incremental policy action.
        self.max_action_step = 0.025

        # --------------------------------------------------
        # Gymnasium spaces
        # --------------------------------------------------

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(7,),
            dtype=np.float32,
        )

        # 7 q
        # 7 dq
        # 3 relative position
        # 6 relative rotation
        # 1 surface distance
        # 3 phase one-hot
        # 1 hold progress
        # 7 target error
        #
        # Total: 35

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(35,),
            dtype=np.float32,
        )

        # --------------------------------------------------
        # Episode state
        # --------------------------------------------------

        self.step_count = 0
        self.approach_steps = 0
        self.hold_count = 0
        self.return_stable_count = 0

        # 0 = approach
        # 1 = hold
        # 2 = return

        self.phase = 0

        self.desired_arm = self.home.copy()

        # Collision-free return waypoint.
        self.return_target = self.home.copy()

        # Return trajectory state.
        self.return_started = False
        self.return_elapsed = 0
        self.return_start = self.home.copy()

        self.previous_distance = None
        self.previous_home_error = None

        self.viewer = None

    # ======================================================
    # Lock all non-controlled joints
    # ======================================================

    def _lock_non_arm(self):

        self.data.qpos[self.locked_qpos_ids] = (
            self.base_qpos[self.locked_qpos_ids]
        )

        self.data.qvel[self.locked_dof_ids] = 0.0

    # ======================================================
    # Palm geometry and relative orientation
    # ======================================================

    def _palm_state(self):

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        pos_a = self.data.geom_xpos[
            self.a_geom
        ].copy()

        pos_b = self.data.geom_xpos[
            self.b_geom
        ].copy()

        rot_a = self.data.geom_xmat[
            self.a_geom
        ].reshape(3, 3).copy()

        rot_b = self.data.geom_xmat[
            self.b_geom
        ].reshape(3, 3).copy()

        # Position of B palm relative to A palm.
        relative_pos = rot_a.T @ (
            pos_b - pos_a
        )

        # Palm normals are local X axes.
        normal_a = rot_a[:, 0]
        normal_b = rot_b[:, 0]

        opposition = float(
            np.dot(normal_a, -normal_b)
        )

        # Desired orientation:
        # opposite palm normal, aligned remaining axes.
        flip = np.diag(
            [-1.0, 1.0, -1.0]
        )

        desired_rot_b = rot_a @ flip

        error_rot = (
            desired_rot_b.T @ rot_b
        )

        trace = np.clip(
            (np.trace(error_rot) - 1.0) / 2.0,
            -1.0,
            1.0,
        )

        orientation_error = float(
            np.arccos(trace)
        )

        fromto = np.zeros(
            6, dtype=np.float64
        )

        distance = float(
            mujoco.mj_geomDistance(
                self.model,
                self.data,
                self.a_geom,
                self.b_geom,
                1.0,
                fromto,
            )
        )

        # Detect actual collision pair separately.
        physical_pair = False

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            pair = {
                int(contact.geom1),
                int(contact.geom2),
            }

            if pair == {
                self.a_geom,
                self.b_geom,
            }:
                physical_pair = True
                break

        physical_contact = (
            physical_pair
            and -self.CONTACT_EPS <= distance <= self.CONTACT_EPS
        )

        return (
            relative_pos,
            error_rot,
            distance,
            opposition,
            orientation_error,
            physical_contact,
        )

    # ======================================================
    # Geometric handshake success
    # ======================================================

    def _handshake_reached(
        self,
        distance,
        opposition,
        orientation_error,
        physical_contact,
    ):

        return bool(
            physical_contact
            and -self.CONTACT_EPS <= distance <= self.CONTACT_EPS
            and opposition >= self.MIN_OPPOSITION
            and orientation_error < self.ORIENTATION_LIMIT
        )

    # ======================================================
    # Observation
    # ======================================================

    def _observation(self):

        q = self.data.qpos[
            self.qpos_ids
        ].copy()

        dq = self.data.qvel[
            self.dof_ids
        ].copy()

        (
            rel_pos,
            rot_error,
            distance,
            _,
            _,
            _,
        ) = self._palm_state()

        rotation_features = np.concatenate(
            [
                rot_error[:, 0],
                rot_error[:, 1],
            ]
        )

        phase_one_hot = np.zeros(
            3, dtype=np.float64
        )

        phase_one_hot[self.phase] = 1.0

        hold_progress = (
            self.hold_count / self.HOLD_STEPS
        )

        # Task target depends on the current phase.
        if self.phase in (0, 1):
            goal_arm = self.target_arm
        else:
            goal_arm = self.return_target

        target_error = goal_arm - q

        obs = np.concatenate(
            [
                q,
                dq,
                rel_pos,
                rotation_features,
                [distance],
                phase_one_hot,
                [hold_progress],
                target_error,
            ]
        )

        return obs.astype(
            np.float32
        )

    # ======================================================
    # Reset
    # ======================================================

    def reset(
        self,
        seed=None,
        options=None,
    ):

        super().reset(seed=seed)

        mujoco.mj_resetData(
            self.model,
            self.data,
        )

        self.data.qpos[:] = self.base_qpos

        self.data.qvel[:] = 0.0

        # G1-B starts with its right arm lowered.
        self.data.qpos[
            self.qpos_ids
        ] = self.home

        self.data.ctrl[:] = 0.0

        self._lock_non_arm()

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        self.step_count = 0
        self.approach_steps = 0
        self.hold_count = 0
        self.return_stable_count = 0
        self.previous_home_error = None

        self.phase = 0

        self.desired_arm = self.home.copy()

        # Collision-free return waypoint.
        self.return_target = self.home.copy()

        # Return trajectory state.
        self.return_started = False
        self.return_elapsed = 0
        self.return_start = self.home.copy()

        self.previous_distance = (
            self._palm_state()[2]
        )

        obs = self._observation()

        info = {
            "phase": "approach",
            "curriculum_stage": self.curriculum_stage,
            "surface_distance": self.previous_distance,
            "target_arm": self.target_arm.copy(),
        }

        return obs, info

    # ======================================================
    # Step
    # ======================================================

    def step(self, action):

        action = np.asarray(
            action,
            dtype=np.float64,
        )

        if action.shape != (7,):
            raise ValueError(
                f"Expected action shape (7,), got {action.shape}"
            )

        if not np.all(np.isfinite(action)):
            raise ValueError(
                "Action contains non-finite values"
            )

        action = np.clip(
            action,
            -1.0,
            1.0,
        )

        self.step_count += 1

        if self.phase == 0:
            self.approach_steps += 1

        # PPO controls approach only.
        if self.phase == 0:
            self.desired_arm += action * self.max_action_step
            self.desired_arm = np.clip(
                self.desired_arm,
                self.lower,
                self.upper,
            )

        # Deterministic smooth return trajectory.
        elif self.phase == 2:
            if not self.return_started:
                self.return_start = self.data.qpos[self.qpos_ids].copy()
                self.return_elapsed = 0.0
                self.return_started = True

            control_dt = self.model.opt.timestep * self.frame_skip
            self.return_elapsed = min(
                self.return_elapsed + control_dt,
                self.RETURN_DURATION,
            )
            progress = self.return_elapsed / self.RETURN_DURATION
            smooth = 3.0 * progress**2 - 2.0 * progress**3

            self.desired_arm = (
                self.return_start
                + smooth * (self.return_target - self.return_start)
            )

        # --------------------------------------------------
        # PD control and MuJoCo simulation
        # --------------------------------------------------

        for _ in range(self.frame_skip):

            q = self.data.qpos[
                self.qpos_ids
            ]

            dq = self.data.qvel[
                self.dof_ids
            ]

            torque = (
                self.kp * (self.desired_arm - q)
                - self.kd * dq
            )

            # Gravity compensation during HOLD and RETURN.
            # Zero velocity temporarily to isolate the gravity term.
            if self.phase in (1, 2):
                saved_qvel = self.data.qvel.copy()
                self.data.qvel[:] = 0.0

                bias = np.zeros(self.model.nv)
                mujoco.mj_rne(
                    self.model,
                    self.data,
                    0,
                    bias,
                )
                gravity = bias[self.dof_ids].copy()

                self.data.qvel[:] = saved_qvel
                torque += gravity

            torque = np.clip(
                torque,
                -self.torque_limit,
                self.torque_limit,
            )

            self.data.ctrl[:] = 0.0

            self.data.ctrl[
                self.actuator_ids
            ] = torque

            mujoco.mj_step(
                self.model,
                self.data,
            )

            self._lock_non_arm()

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        (
            _,
            _,
            distance,
            opposition,
            orientation_error,
            physical_contact,
        ) = self._palm_state()

        handshake_reached = self._handshake_reached(
            distance,
            opposition,
            orientation_error,
            physical_contact,
        )

        reward = -0.01

        terminated = False
        success = False

        # --------------------------------------------------
        # Phase 0: APPROACH
        # --------------------------------------------------

        if self.phase == 0:

            # Dense geometric reward.
            reward += (
                1.2
                * np.exp(
                    -abs(distance) / 0.06
                )
            )

            reward += 0.3 * opposition

            reward += (
                0.3
                * np.exp(
                    -orientation_error / 0.5
                )
            )

            # Penalize palm penetration beyond contact tolerance.
            penetration = max(0.0, -distance - self.CONTACT_EPS)
            reward -= 0.5 * penetration / self.CONTACT_EPS

            # Reward progress towards the palm.
            if self.previous_distance is not None:

                reward += 12.0 * (
                    abs(self.previous_distance) - abs(distance)
                )

            # Geometric handshake event.
            if handshake_reached:

                reward += 15.0

                self.phase = 1
                self.hold_count = 0

                # Apply a small Cartesian preload to stabilize physical
                # palm contact during HOLD (2 mm toward G1-A).
                mujoco.mj_forward(self.model, self.data)

                palm_b_pos = self.data.geom_xpos[self.b_geom].copy()
                palm_a_normal = self.data.geom_xmat[
                    self.a_geom
                ].reshape(3, 3)[:, 0].copy()
                preload_direction = -palm_a_normal

                palm_b_body = int(
                    self.model.geom_bodyid[self.b_geom]
                )

                jacp = np.zeros((3, self.model.nv))
                jacr = np.zeros((3, self.model.nv))

                mujoco.mj_jac(
                    self.model,
                    self.data,
                    jacp,
                    jacr,
                    palm_b_pos,
                    palm_b_body,
                )

                arm_jacobian = jacp[:, self.dof_ids]

                preload_delta, *_ = np.linalg.lstsq(
                    arm_jacobian,
                    preload_direction * 0.002,
                    rcond=None,
                )

                self.desired_arm = (
                    self.data.qpos[self.qpos_ids].copy()
                    + preload_delta
                )


                if self.curriculum_stage == 1:

                    reward += 15.0

                    terminated = True
                    success = True

            elif (
                self.approach_steps
                >= self.APPROACH_LIMIT
            ):

                reward -= 5.0

        # --------------------------------------------------
        # Phase 1: HOLD
        # --------------------------------------------------

        elif self.phase == 1:
            # Hold only while physical palm contact and handshake geometry persist.
            hold_valid = (
                physical_contact
                and -self.CONTACT_EPS <= distance <= self.CONTACT_EPS
                and opposition >= self.MIN_OPPOSITION
                and orientation_error < self.ORIENTATION_LIMIT
            )

            if hold_valid:
                self.hold_count += 1
                reward += 2.0 + opposition
            else:
                self.hold_count = 0
                reward -= 1.0

            if self.hold_count >= self.HOLD_STEPS:
                reward += 10.0
                self.phase = 2
                self.return_started = False
                self.return_elapsed = 0.0
                self.return_start = self.data.qpos[self.qpos_ids].copy()
                self.desired_arm = self.return_start.copy()

        # --------------------------------------------------
        # Phase 2: RETURN
        # --------------------------------------------------
        else:
            q = self.data.qpos[self.qpos_ids]
            home_error = float(
                np.linalg.norm(q - self.return_target)
            )

            if self.previous_home_error is not None:
                progress = self.previous_home_error - home_error
                reward += 15.0 * progress

            reward += 4.0 * np.exp(-home_error / 0.20)

            arm_velocity = float(
                np.linalg.norm(self.data.qvel[self.dof_ids])
            )

            if (
                home_error < self.RETURN_TOLERANCE
                and arm_velocity < self.RETURN_VELOCITY_TOLERANCE
            ):
                self.return_stable_count += 1
                reward += 2.0
            else:
                self.return_stable_count = 0

            self.previous_home_error = home_error

            if self.return_stable_count >= 10:
                reward += 30.0
                terminated = True
                success = True

        # Finalize step
        # --------------------------------------------------

        self.previous_distance = distance

        obs = self._observation()

        if not np.all(np.isfinite(obs)):

            reward = -20.0
            terminated = True

        truncated = (
            self.step_count >= self.MAX_STEPS
            or (
                self.phase == 0
                and self.approach_steps >= self.APPROACH_LIMIT
                and self.curriculum_stage == 2
            )
        )

        phase_name = (
            "approach",
            "hold",
            "return",
        )[self.phase]

        info = {
            "phase": phase_name,
            "surface_distance": distance,
            "physical_contact": physical_contact,
            "handshake_reached": handshake_reached,
            "opposition": opposition,
            "orientation_error": orientation_error,
            "hold_count": self.hold_count,
            "return_error": float(
                np.linalg.norm(
                    self.data.qpos[self.qpos_ids] - self.return_target
                )
            ),
            "return_stable_count": self.return_stable_count,
            "start_pose_deg": self.START_POSE_DEG.copy(),
            "success": success,
            "curriculum_stage": self.curriculum_stage,
        }

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info,
        )

    # ======================================================
    # Rendering
    # ======================================================

    def render(self):

        if self.render_mode != "human":
            return

        if self.viewer is None:

            from mujoco.viewer import launch_passive

            self.viewer = launch_passive(
                self.model,
                self.data,
            )

        self.viewer.sync()

    # ======================================================
    # Close
    # ======================================================

    def close(self):

        if self.viewer is not None:

            self.viewer.close()
            self.viewer = None
