"""Direction 1 — Real Articulated MuJoCo Physical Shock Environments.

Injects genuine physical faults & regime shifts directly into MuJoCo's `mjModel`
physics parameters (body masses, actuator gear/cross-coupling, joint damping,
ground friction) on standard Gymnasium robotics benchmarks:
  - `Reacher-v5`     (2-DOF articulated robot arm, 10-D obs, 2-D torques)
  - `HalfCheetah-v5` (6-DOF dynamic legged robot with ground contact, 17-D obs, 6-D torques)

Supports mid-episode live physical shocks without resetting the robot state so we can
test real-time wound detection, online Residual-DNA spawning, and instant DNA hot-swapping.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np


@dataclass(frozen=True)
class ShockSpec:
    name: str
    description: str
    # Multiplicative actuator gain per actuator (None = unchanged)
    act_scale: Optional[Tuple[float, ...]] = None
    # Additive actuator cross-coupling matrix (2x2 or nu x nu) applied to actions
    act_mix: Optional[Tuple[Tuple[float, ...], ...]] = None
    # Constant additive torque bias (joint stiction / hydraulic leak / gravity pull)
    act_bias: Optional[Tuple[float, ...]] = None
    # Body mass multipliers by body index
    body_mass_scale: Optional[Dict[int, float]] = None
    # Joint damping multipliers (applied to all movable joints)
    damping_scale: float = 1.0
    # Ground/geom friction multiplier (axis 0 sliding friction)
    friction_scale: float = 1.0


REACHER_SHOCKS: Dict[str, ShockSpec] = {
    "nominal": ShockSpec(
        name="nominal",
        description="Healthy 2-DOF MuJoCo Reacher arm",
    ),
    "actuator_damage": ShockSpec(
        name="actuator_damage",
        description="Servo-1 75% torque loss + actuator polarity inversion & cross-coupling",
        act_scale=(0.90, -0.35),
        act_mix=((1.0, 0.35), (-0.40, 1.0)),
        damping_scale=1.6,
    ),
    "heavy_payload": ShockSpec(
        name="heavy_payload",
        description="5.0x distal link/tip payload mass + 4.0x joint damping + gravity droop bias",
        body_mass_scale={2: 4.5, 3: 5.5},
        damping_scale=4.0,
        act_bias=(-0.35, 0.25),
    ),
    "joint_stiction": ShockSpec(
        name="joint_stiction",
        description="Joint-0 65% torque drop + strong asymmetric hydraulic bias",
        act_scale=(0.35, 0.85),
        act_bias=(0.45, -0.40),
        damping_scale=2.8,
    ),
}

HALFCHEETAH_SHOCKS: Dict[str, ShockSpec] = {
    "nominal": ShockSpec(
        name="nominal",
        description="Healthy 6-DOF MuJoCo HalfCheetah",
    ),
    "leg_damage": ShockSpec(
        name="leg_damage",
        description="Rear-thigh & rear-shin 80% actuator failure + stiff damaged joints",
        act_scale=(0.20, 0.20, 0.50, 1.0, 1.0, 1.0),
        damping_scale=2.2,
    ),
    "front_leg_flip": ShockSpec(
        name="front_leg_flip",
        description="Front-thigh polarity inversion + front-shin 75% torque drop",
        act_scale=(1.0, 1.0, 1.0, -0.75, 0.25, 0.60),
        damping_scale=1.5,
    ),
    "ice_payload": ShockSpec(
        name="ice_payload",
        description="Slippery ice ground (0.20x friction) + 2.2x heavy torso payload",
        body_mass_scale={1: 2.2},
        friction_scale=0.20,
        damping_scale=1.3,
    ),
    "unseen_combo": ShockSpec(
        name="unseen_combo",
        description="Simultaneous rear-leg 65% loss + front-thigh flip + 1.8x torso mass",
        act_scale=(0.35, 0.35, 0.80, -0.65, 0.50, 0.85),
        body_mass_scale={1: 1.8},
        friction_scale=0.55,
        damping_scale=1.5,
    ),
}

ANT_SHOCKS: Dict[str, ShockSpec] = {
    "nominal": ShockSpec(
        name="nominal",
        description="Healthy 8-DOF 3D MuJoCo Quadruped Ant",
    ),
    "leg_amputation": ShockSpec(
        name="leg_amputation",
        description="Front-left leg 90% actuator failure + stiff damaged joints",
        act_scale=(0.10, 0.10, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        damping_scale=2.0,
    ),
    "diag_leg_flip": ShockSpec(
        name="diag_leg_flip",
        description="Diagonal front-right & back-left hip polarity inversion + ankle loss",
        act_scale=(1.0, 1.0, -0.75, 0.40, -0.75, 0.40, 1.0, 1.0),
        damping_scale=1.4,
    ),
    "heavy_ice": ShockSpec(
        name="heavy_ice",
        description="Slippery ice floor (0.20x friction) + 2.4x heavy 3D torso payload",
        body_mass_scale={1: 2.4},
        friction_scale=0.20,
        damping_scale=1.3,
    ),
}

PUSHER_SHOCKS: Dict[str, ShockSpec] = {
    "nominal": ShockSpec(
        name="nominal",
        description="Healthy 7-DOF MuJoCo Pusher manipulator arm",
    ),
    "shoulder_elbow_damage": ShockSpec(
        name="shoulder_elbow_damage",
        description="Shoulder-pan & elbow-flex 75% torque loss + 2.5x joint damping",
        act_scale=(0.25, 0.85, 0.85, 0.25, 0.90, 1.0, 1.0),
        damping_scale=2.5,
    ),
    "shoulder_flip": ShockSpec(
        name="shoulder_flip",
        description="Shoulder-pan polarity inversion (-0.75) + upper-arm 65% torque drop",
        act_scale=(-0.75, 0.85, 0.35, 0.90, 1.0, 1.0, 1.0),
        damping_scale=1.4,
    ),
    "heavy_arm_damping": ShockSpec(
        name="heavy_arm_damping",
        description="3.8x forearm/wrist payload mass + 3.5x joint damping",
        body_mass_scale={4: 2.5, 7: 3.8, 9: 3.8},
        damping_scale=3.5,
    ),
}


class MuJoCoShockEnv:
    """Wrapper over real Gymnasium MuJoCo environments with live injectable physical shocks."""

    def __init__(self, env_id: str = "Reacher-v5", seed: int = 42):
        self.env_id = env_id
        if "Ant" in env_id:
            self.env = gym.make(env_id, include_cfrc_ext_in_observation=False)
            self.shocks = ANT_SHOCKS
        elif "Pusher" in env_id:
            self.env = gym.make(env_id)
            self.shocks = PUSHER_SHOCKS
        elif "Reacher" in env_id:
            self.env = gym.make(env_id)
            self.shocks = REACHER_SHOCKS
        else:
            self.env = gym.make(env_id)
            self.shocks = HALFCHEETAH_SHOCKS
        self.active_shock: ShockSpec = self.shocks["nominal"]
        self._seed = seed

        # Snapshot exact pristine MuJoCo mjModel arrays so restoring `nominal` is 100% lossless
        m = self.env.unwrapped.model
        self._orig_body_mass = m.body_mass.copy()
        self._orig_dof_damping = m.dof_damping.copy()
        self._orig_geom_friction = m.geom_friction.copy()
        self._orig_act_gear = m.actuator_gear.copy()

        self.obs_dim = int(self.env.observation_space.shape[0])
        self.act_dim = int(self.env.action_space.shape[0])
        self.act_low = self.env.action_space.low.astype(np.float32)
        self.act_high = self.env.action_space.high.astype(np.float32)

    def _recompute_const_preserving_state(self) -> None:
        """Recompute MuJoCo derived constants without teleporting qpos/qvel back to qpos0 mid-episode!"""
        m = self.env.unwrapped.model
        d = self.env.unwrapped.data
        qpos_bak = d.qpos.copy()
        qvel_bak = d.qvel.copy()
        mujoco.mj_setConst(m, d)
        d.qpos[:] = qpos_bak
        d.qvel[:] = qvel_bak
        mujoco.mj_forward(m, d)

    def set_shock(self, shock_name: str) -> ShockSpec:
        """Apply a real physical shock directly to MuJoCo's physics engine (works live mid-episode!)."""
        spec = self.shocks[shock_name]
        self.active_shock = spec
        m = self.env.unwrapped.model

        # Always reset from pristine nominal parameters first so shocks never accidentally stack
        m.body_mass[:] = self._orig_body_mass
        m.dof_damping[:] = self._orig_dof_damping
        m.geom_friction[:] = self._orig_geom_friction
        m.actuator_gear[:] = self._orig_act_gear

        if spec.body_mass_scale:
            for b_idx, mult in spec.body_mass_scale.items():
                if 0 <= b_idx < len(m.body_mass):
                    m.body_mass[b_idx] = self._orig_body_mass[b_idx] * float(mult)
        if spec.damping_scale != 1.0:
            m.dof_damping[:] = self._orig_dof_damping * float(spec.damping_scale)
        if spec.friction_scale != 1.0:
            m.geom_friction[:, 0] = self._orig_geom_friction[:, 0] * float(spec.friction_scale)

        self._recompute_const_preserving_state()
        return spec

    def set_custom_cheetah_physics(
        self,
        torso_mass_mult: float = 1.0,
        friction_mult: float = 1.0,
        rear_leg_health: float = 1.0,
        front_leg_gain: float = 1.0,
        damping_mult: float = 1.0,
    ) -> None:
        """Apply continuous hidden physical parameters directly to MuJoCo HalfCheetah."""
        spec = ShockSpec(
            name="custom_continuous",
            description="Continuous hidden physical parameters",
            act_scale=(float(rear_leg_health), float(rear_leg_health), 1.0, float(front_leg_gain), max(0.25, abs(float(front_leg_gain))), 1.0),
            body_mass_scale={1: float(torso_mass_mult)},
            friction_scale=float(friction_mult),
            damping_scale=float(damping_mult),
        )
        self.active_shock = spec
        m = self.env.unwrapped.model
        m.body_mass[:] = self._orig_body_mass
        m.dof_damping[:] = self._orig_dof_damping * float(damping_mult)
        m.geom_friction[:] = self._orig_geom_friction
        m.actuator_gear[:] = self._orig_act_gear
        m.body_mass[1] = self._orig_body_mass[1] * float(torso_mass_mult)
        m.geom_friction[:, 0] = self._orig_geom_friction[:, 0] * float(friction_mult)
        self._recompute_const_preserving_state()

    def set_custom_pusher_physics(
        self,
        shoulder_pan_gain: float = 1.0,
        elbow_health: float = 1.0,
        damping_mult: float = 1.0,
        forearm_mass_mult: float = 1.0,
    ) -> None:
        """Apply continuous hidden physical parameters directly to 7-DOF MuJoCo Pusher arm."""
        spec = ShockSpec(
            name="custom_pusher_continuous",
            description="Continuous 7-DOF Pusher hidden physical parameters",
            act_scale=(float(shoulder_pan_gain), 0.90, max(0.35, abs(float(shoulder_pan_gain))), float(elbow_health), 1.0, 1.0, 1.0),
            body_mass_scale={4: 0.5 + 0.5 * float(forearm_mass_mult), 7: float(forearm_mass_mult), 9: float(forearm_mass_mult)},
            damping_scale=float(damping_mult),
        )
        self.active_shock = spec
        m = self.env.unwrapped.model
        m.body_mass[:] = self._orig_body_mass
        m.dof_damping[:] = self._orig_dof_damping * float(damping_mult)
        m.geom_friction[:] = self._orig_geom_friction
        m.actuator_gear[:] = self._orig_act_gear
        for b_idx, mult in spec.body_mass_scale.items():
            if 0 <= b_idx < len(m.body_mass):
                m.body_mass[b_idx] = self._orig_body_mass[b_idx] * float(mult)
        self._recompute_const_preserving_state()

    def perturb_pusher_object(self, dx: float = -0.09, dy: float = -0.10) -> np.ndarray:
        """Inject an external physical disturbance knocking the pushed cylinder off-axis mid-episode."""
        d = self.env.unwrapped.data
        m = self.env.unwrapped.model
        # In Pusher-v5, qpos[7:9] are the cylinder's (obj_slidex, obj_slidey) table coordinates
        d.qpos[7] += float(dx)
        d.qpos[8] += float(dy)
        d.qvel[7:9] = 0.0
        mujoco.mj_forward(m, d)
        return np.asarray(self.env.unwrapped._get_obs(), dtype=np.float32)

    def set_custom_ant_physics(
        self,
        torso_mass_mult: float = 1.0,
        friction_mult: float = 1.0,
        fl_leg_health: float = 1.0,
        diag_hip_gain: float = 1.0,
        damping_mult: float = 1.0,
    ) -> None:
        """Apply continuous hidden physical parameters directly to 8-DOF 3D MuJoCo Ant."""
        spec = ShockSpec(
            name="custom_ant_continuous",
            description="Continuous 3D Ant hidden physical parameters",
            act_scale=(
                float(fl_leg_health), float(fl_leg_health),
                float(diag_hip_gain), max(0.35, abs(float(diag_hip_gain))),
                float(diag_hip_gain), max(0.35, abs(float(diag_hip_gain))),
                1.0, 1.0,
            ),
            body_mass_scale={1: float(torso_mass_mult)},
            friction_scale=float(friction_mult),
            damping_scale=float(damping_mult),
        )
        self.active_shock = spec
        m = self.env.unwrapped.model
        m.body_mass[:] = self._orig_body_mass
        m.dof_damping[:] = self._orig_dof_damping * float(damping_mult)
        m.geom_friction[:] = self._orig_geom_friction
        m.actuator_gear[:] = self._orig_act_gear
        m.body_mass[1] = self._orig_body_mass[1] * float(torso_mass_mult)
        m.geom_friction[:, 0] = self._orig_geom_friction[:, 0] * float(friction_mult)
        self._recompute_const_preserving_state()

    def set_custom_pusher_physics(
        self,
        shoulder_pan_gain: float = 1.0,
        elbow_health: float = 1.0,
        damping_mult: float = 1.0,
        forearm_mass_mult: float = 1.0,
    ) -> None:
        """Apply continuous hidden physical parameters directly to 7-DOF MuJoCo Pusher arm."""
        spec = ShockSpec(
            name="custom_pusher_continuous",
            description="Continuous 7-DOF Pusher hidden physical parameters",
            act_scale=(float(shoulder_pan_gain), 0.90, max(0.35, abs(float(shoulder_pan_gain))), float(elbow_health), 1.0, 1.0, 1.0),
            body_mass_scale={4: 0.5 + 0.5 * float(forearm_mass_mult), 7: float(forearm_mass_mult), 9: float(forearm_mass_mult)},
            damping_scale=float(damping_mult),
        )
        self.active_shock = spec
        m = self.env.unwrapped.model
        m.body_mass[:] = self._orig_body_mass
        m.dof_damping[:] = self._orig_dof_damping * float(damping_mult)
        m.geom_friction[:] = self._orig_geom_friction
        m.actuator_gear[:] = self._orig_act_gear
        for b_idx, mult in spec.body_mass_scale.items():
            if 0 <= b_idx < len(m.body_mass):
                m.body_mass[b_idx] = self._orig_body_mass[b_idx] * float(mult)
        self._recompute_const_preserving_state()

    def perturb_pusher_object(self, dx: float = -0.09, dy: float = -0.10) -> np.ndarray:
        """Inject an external physical disturbance knocking the pushed cylinder off-axis mid-episode."""
        d = self.env.unwrapped.data
        m = self.env.unwrapped.model
        # In Pusher-v5, qpos[7:9] are the cylinder's (obj_slidex, obj_slidey) table coordinates
        d.qpos[7] += float(dx)
        d.qpos[8] += float(dy)
        d.qvel[7:9] = 0.0
        mujoco.mj_forward(m, d)
        return np.asarray(self.env.unwrapped._get_obs(), dtype=np.float32)

    def _transform_action(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32).copy()
        spec = self.active_shock
        if spec.act_mix is not None:
            mat = np.asarray(spec.act_mix, dtype=np.float32)
            a = mat @ a
        if spec.act_scale is not None:
            a = a * np.asarray(spec.act_scale, dtype=np.float32)
        if spec.act_bias is not None:
            a = a + np.asarray(spec.act_bias, dtype=np.float32)
        return np.clip(a, self.act_low, self.act_high)

    def reset(self, seed: Optional[int] = None, shock_name: Optional[str] = None) -> np.ndarray:
        if shock_name is not None:
            self.set_shock(shock_name)
        obs, _ = self.env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        phys_act = self._transform_action(action)
        obs, reward, term, trunc, info = self.env.step(phys_act)
        return np.asarray(obs, dtype=np.float32), float(reward), bool(term), bool(trunc), info

    def close(self) -> None:
        self.env.close()


def collect_transitions(
    env: MuJoCoShockEnv,
    shock_name: str,
    n_episodes: int,
    steps_per_ep: int,
    seed_base: int = 100,
    action_scale: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect smooth exploration transitions (s_t, a_t, s_{t+1}) under a chosen MuJoCo shock."""
    rng = np.random.default_rng(seed_base)
    S, A, S_next = [], [], []
    env.set_shock(shock_name)
    for ep in range(n_episodes):
        obs = env.reset(seed=seed_base + ep)
        # Correlated OU-like action sequence covers both high-velocity and steady states cleanly
        act = np.zeros(env.act_dim, dtype=np.float32)
        for _ in range(steps_per_ep):
            act = 0.55 * act + 0.45 * rng.uniform(-action_scale, action_scale, size=env.act_dim).astype(np.float32)
            act = np.clip(act, env.act_low, env.act_high)
            nxt, _, term, trunc, _ = env.step(act)
            S.append(obs)
            A.append(act)
            S_next.append(nxt)
            obs = nxt
            if term or trunc:
                obs = env.reset(seed=seed_base + ep + 1000)
                act[:] = 0.0
    return (
        np.asarray(S, dtype=np.float32),
        np.asarray(A, dtype=np.float32),
        np.asarray(S_next, dtype=np.float32),
    )


def collect_rollout_trajectories(
    env: MuJoCoShockEnv,
    shock_name: str,
    n_trajs: int = 24,
    horizon: int = 12,
    seed_base: int = 9000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect held-out H-step trajectories (s_0, A[0:H], S_true[1:H+1]) for strict multi-step evaluation."""
    rng = np.random.default_rng(seed_base)
    S0, As, S_seq = [], [], []
    env.set_shock(shock_name)
    for ep in range(n_trajs):
        obs = env.reset(seed=seed_base + ep)
        # Warm up 5 steps so evaluation begins from realistic moving robot states
        for _ in range(5):
            obs, _, _, _, _ = env.step(rng.uniform(-0.7, 0.7, size=env.act_dim).astype(np.float32))
        s0 = obs.copy()
        acts, states = [], []
        act = np.zeros(env.act_dim, dtype=np.float32)
        for _ in range(horizon):
            act = 0.5 * act + 0.5 * rng.uniform(-0.85, 0.85, size=env.act_dim).astype(np.float32)
            obs, _, _, _, _ = env.step(act)
            acts.append(act.copy())
            states.append(obs.copy())
        S0.append(s0)
        As.append(acts)
        S_seq.append(states)
    return (
        np.asarray(S0, dtype=np.float32),
        np.asarray(As, dtype=np.float32),
        np.asarray(S_seq, dtype=np.float32),
    )
