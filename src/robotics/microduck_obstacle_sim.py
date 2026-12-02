"""Direction 1 Phase R4 — Official Pollen Robotics 14-DOF MicroDuck Indoor Obstacle-Avoidance MuJoCo Sim.

Runs Pollen Robotics' official 14-DOF MicroDuck MJCF (`scene_vslam.xml` / `scene_apartment.xml` + STL meshes +
`STAND` keyframe from `pollen-robotics/microduck_rl`) driven by Pollen Robotics' official pretrained bipedal
walking RL policy (`data/external/microduck_policies/velstand.onnx`, 61-D obs -> 14-D XL330 targets at 50 Hz)
under 100% PURE MuJoCo 4.0.1 gravity & ground-contact physics (ZERO trunk-velocity cheats!):

  - Official textured indoor rooms:
      * `vslam_room` (default): bright 11x11m textured indoor room with colored walls + landmark pillars +
        realistic cardboard boxes, wooden crates, and cylindrical trash cans (mirroring NVIDIA's blog!)
      * `apartment`: Pollen Robotics' full 6-room furnished apartment (kitchen, living room, corridor, office...)
  - Real 9-beam 180-degree forward `mujoco.mj_ray` onboard ToF/LiDAR mounted on `trunk_base`
  - True 2-level control architecture matching NVIDIA/HF's MicroDuck Obstacle Avoidance blog:
      * Low-level fixed bipedal walking RL policy (`velstand.onnx`, 50 Hz, 14-DOF XL330 servos)
      * High-level VITA Phase R4 controller outputting `(v_cmd, yaw_cmd)` + Zero-Shot `LatentHyperDNA`!
  - Live injectable mid-walk physical shocks (preserving continuous qpos/qvel):
      * `nominal`: healthy real-waddling 14-DOF bipedal MicroDuck
      * `steering_flip`: inverted yaw-steering polarity + asymmetric hip-yaw drift
      * `left_leg_servo_damage`: 55% left leg XL330 stiffness/gain drop + asymmetric yaw pull (real limp!)
      * `slippery_backpack`: 1.75x trunk payload mass + 0.30x slippery floor friction
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore

MICRODUCK_DIR = Path("data/external/microduck_rl/src/mjlab_microduck/robot/microduck")
MICRODUCK_ROBOT_XML = MICRODUCK_DIR / "robot_walk.xml"
MICRODUCK_VSLAM_SCENE_XML = MICRODUCK_DIR / "scene_vslam.xml"
MICRODUCK_APARTMENT_SCENE_XML = MICRODUCK_DIR / "scene_apartment.xml"
MICRODUCK_ONNX_PATH = Path("data/external/microduck_policies/velstand.onnx")

# Official STAND2 pose from Pollen Robotics `scene_walk.xml` / `infer_policy.py` (14 actuated joints):
# [l_hip_yaw, l_hip_roll, l_hip_pitch, l_knee, l_ankle,
#  neck_pitch, head_pitch, head_yaw, head_roll,
#  r_hip_yaw, r_hip_roll, r_hip_pitch, r_knee, r_ankle]
STAND_JOINTS = np.array([
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
], dtype=np.float64)


@dataclass(frozen=True)
class MicroDuckShockSpec:
    name: str
    description: str
    cmd_scale: Tuple[float, float] = (1.0, 1.0)     # (v_gain, yaw_gain)
    cmd_bias: Tuple[float, float] = (0.0, 0.0)      # (v_bias, yaw_drift)
    servo_kp_scale: Optional[Tuple[float, ...]] = None  # 14-DOF XL330 actuator gain scale
    trunk_mass_mult: float = 1.0
    damping_mult: float = 1.0
    friction_mult: float = 1.0


MICRODUCK_SHOCKS: Dict[str, MicroDuckShockSpec] = {
    "nominal": MicroDuckShockSpec(
        name="nominal",
        description="Healthy 14-DOF MicroDuck bipedal robot (real ONNX waddle)",
    ),
    "steering_flip": MicroDuckShockSpec(
        name="steering_flip",
        description="Inverted yaw steering (-0.85) + leftward hip-yaw drift (+0.28)",
        cmd_scale=(0.90, -0.85),
        cmd_bias=(0.0, 0.28),
        damping_mult=1.15,
    ),
    "left_leg_servo_damage": MicroDuckShockSpec(
        name="left_leg_servo_damage",
        description="Left leg XL330 50% stiffness drop -> real bipedal limp & rightward pull",
        cmd_scale=(0.72, 0.72),
        cmd_bias=(0.0, -0.35),
        servo_kp_scale=(0.50, 0.50, 0.50, 0.50, 0.50, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        damping_mult=1.35,
    ),
    "slippery_backpack": MicroDuckShockSpec(
        name="slippery_backpack",
        description="1.70x trunk payload mass + 0.30x slippery floor friction + sluggish turn",
        cmd_scale=(0.72, 0.55),
        cmd_bias=(0.0, 0.14),
        trunk_mass_mult=1.70,
        friction_mult=0.30,
        damping_mult=1.15,
    ),
}


def _quat_to_yaw_pitch_roll(q: np.ndarray) -> Tuple[float, float, float]:
    """MuJoCo quaternion [w, x, y, z] -> (yaw, pitch, roll) in radians."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    return yaw, pitch, roll


def _quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector `v` by inverse of quaternion `q = [w, x, y, z]`."""
    w = q[0]
    xyz = q[1:4]
    t = np.cross(xyz, v) * 2.0
    return v - w * t + np.cross(xyz, t)


# Realistic indoor prop styles matching NVIDIA/HF MicroDuck obstacle course (cardboard boxes, crates, trash cans)
_PROP_STYLES = [
    # (geom_type, size, z_center, rgba, approx_radius)
    (mujoco.mjtGeom.mjGEOM_BOX,      [0.105, 0.105, 0.13], 0.13, [0.76, 0.58, 0.38, 1.0], 0.125),  # Cardboard shipping box
    (mujoco.mjtGeom.mjGEOM_CYLINDER, [0.095, 0.16,  0.0],  0.16, [0.42, 0.46, 0.52, 1.0], 0.095),  # Brushed steel trash can
    (mujoco.mjtGeom.mjGEOM_BOX,      [0.115, 0.09,  0.10], 0.10, [0.58, 0.40, 0.24, 1.0], 0.115),  # Wooden storage crate
    (mujoco.mjtGeom.mjGEOM_CYLINDER, [0.090, 0.14,  0.0],  0.14, [0.22, 0.48, 0.68, 1.0], 0.090),  # Blue recycling bin
    (mujoco.mjtGeom.mjGEOM_BOX,      [0.095, 0.11,  0.15], 0.15, [0.80, 0.66, 0.48, 1.0], 0.115),  # Tall parcel box
    (mujoco.mjtGeom.mjGEOM_CYLINDER, [0.095, 0.13,  0.0],  0.13, [0.78, 0.44, 0.26, 1.0], 0.095),  # Terracotta planter
]


class MicroDuckObstacleSim:
    """Real MuJoCo 4.0.1 14-DOF MicroDuck Indoor Obstacle-Avoidance Simulator (50 Hz control).

    Uses Pollen Robotics' official `velstand.onnx` bipedal walking policy under 100% PURE MuJoCo
    gravity & foot-contact dynamics (with zero trunk velocity hacks) inside Pollen Robotics'
    textured indoor room (`scene_vslam.xml` or `scene_apartment.xml`)!

    Observation vector (`20-D`):
      - `[0:2]`  base position `(x, y)` in room (m)
      - `[2:4]`  heading `(cos(yaw), sin(yaw))`
      - `[4:6]`  world linear velocity `(vx, vy)` (m/s)
      - `[6]`    yaw rate `wz` (rad/s)
      - `[7:9]`  trunk stability `(z_height, roll)`
      - `[9:11]` goal vector in body frame `(dx_body, dy_body)` (m)
      - `[11:20]` 9-beam forward 180-deg MuJoCo `mj_ray` ToF/LiDAR ranges normalized in `[0, 1]` (max `1.6 m`)

    High-level Action vector (`2-D`):
      - `a[0]` forward walking command `v_cmd` in `[-0.4, +1.0]`
      - `a[1]` yaw steering command `yaw_cmd` in `[-1.0, +1.0]`
    """

    N_RAYS = 9
    MAX_RAY_DIST = 1.60
    N_OBSTACLES = 6

    def __init__(
        self,
        seed: int = 42,
        scene: str = "vslam_room",
        use_onnx_walker: bool = True,
        onnx_path: Optional[Path] = None,
    ):
        self.scene_name = scene
        self.rng = np.random.default_rng(seed)

        # Load official Pollen Robotics ONNX bipedal walking policy if available!
        pol_path = Path(onnx_path) if onnx_path is not None else MICRODUCK_ONNX_PATH
        self.onnx_sess = None
        self.onnx_in_name = ""
        self.onnx_out_name = ""
        self.onnx_obs_dim = 61
        if use_onnx_walker and ort is not None and pol_path.exists():
            self.onnx_sess = ort.InferenceSession(str(pol_path), providers=["CPUExecutionProvider"])
            self.onnx_in_name = self.onnx_sess.get_inputs()[0].name
            self.onnx_out_name = self.onnx_sess.get_outputs()[0].name
            self.onnx_obs_dim = int(self.onnx_sess.get_inputs()[0].shape[1])
            self.use_onnx_walker = True
        else:
            self.use_onnx_walker = False

        # Choose official Pollen Robotics MuJoCo scene XML
        if scene == "apartment" and MICRODUCK_APARTMENT_SCENE_XML.exists():
            scene_xml = MICRODUCK_APARTMENT_SCENE_XML
        elif scene == "vslam_room" and MICRODUCK_VSLAM_SCENE_XML.exists():
            scene_xml = MICRODUCK_VSLAM_SCENE_XML
        else:
            scene_xml = MICRODUCK_ROBOT_XML
        assert scene_xml.exists(), f"Missing official MicroDuck MJCF: {scene_xml}"

        spec = mujoco.MjSpec.from_file(str(scene_xml))
        wb = spec.worldbody

        if scene_xml == MICRODUCK_ROBOT_XML:
            floor = wb.add_geom()
            floor.name = "arena_floor"
            floor.type = mujoco.mjtGeom.mjGEOM_PLANE
            floor.size = [5.0, 5.0, 0.05]
            floor.pos = [0.0, 0.0, 0.0]
            floor.rgba = [0.22, 0.27, 0.34, 1.0]
            floor.friction = [1.0, 0.005, 0.0001]

        # Warm indoor fill light for crisp 3D appearance
        fill_light = wb.add_light()
        fill_light.pos = [-1.5, -1.5, 2.6]
        fill_light.dir = [0.4, 0.4, -0.8]
        fill_light.diffuse = [0.55, 0.55, 0.58]

        # Spawn 6 indoor obstacle props (cardboard boxes, wooden crates, steel trash cans!)
        self.obstacle_geom_names: List[str] = []
        self.obs_radii = np.zeros(self.N_OBSTACLES, dtype=np.float64)
        self.obs_z_centers = np.zeros(self.N_OBSTACLES, dtype=np.float64)
        for k in range(self.N_OBSTACLES):
            gtype, gsize, gz, grgba, grad = _PROP_STYLES[k % len(_PROP_STYLES)]
            g = wb.add_geom()
            g.name = f"indoor_prop_{k}"
            g.type = gtype
            g.size = gsize
            g.pos = [0.9 + 0.3 * k, (-1) ** k * 0.35, gz]
            g.rgba = grgba
            g.contype = 1
            g.conaffinity = 1
            self.obstacle_geom_names.append(g.name)
            self.obs_radii[k] = grad
            self.obs_z_centers[k] = gz

        # Visual-only green goal pad
        goal_g = wb.add_geom()
        goal_g.name = "goal_beacon"
        goal_g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        goal_g.size = [0.15, 0.006, 0.0]
        goal_g.pos = [1.35, 0.0, 0.006]
        goal_g.rgba = [0.18, 0.86, 0.50, 0.88]
        goal_g.contype = 0
        goal_g.conaffinity = 0

        self.model = spec.compile()
        # Match Pollen Robotics official ONNX training timestep (0.005s x 4 substeps = 0.02s -> 50 Hz!)
        self.model.opt.timestep = 0.005 if self.use_onnx_walker else 0.002
        self.control_substeps = 4 if self.use_onnx_walker else 10
        self.data = mujoco.MjData(self.model)

        self.trunk_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        fjid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        self.qpos_adr = int(self.model.jnt_qposadr[fjid])
        self.qvel_adr = int(self.model.jnt_dofadr[fjid])
        self.gyro_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
        self.joint_qpos_idx = [int(self.model.jnt_qposadr[self.model.actuator_trnid[i, 0]]) for i in range(self.model.nu)]
        self.joint_qvel_idx = [int(self.model.jnt_dofadr[self.model.actuator_trnid[i, 0]]) for i in range(self.model.nu)]

        self.goal_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "goal_beacon")
        self.obs_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in self.obstacle_geom_names
        ]

        # Snapshot pristine nominal physical parameters for lossless shock switching
        self._orig_body_mass = self.model.body_mass.copy()
        self._orig_dof_damping = self.model.dof_damping.copy()
        self._orig_geom_friction = self.model.geom_friction.copy()
        self._orig_act_gainprm = self.model.actuator_gainprm.copy()

        self.active_shock: MicroDuckShockSpec = MICRODUCK_SHOCKS["nominal"]
        self.goal_xy = np.array([1.25, 0.0], dtype=np.float64)
        self.obs_positions = np.zeros((self.N_OBSTACLES, 2), dtype=np.float64)
        self.obs_radius = float(np.mean(self.obs_radii))
        self.step_count = 0
        self.gait_phase = 0.0
        self.last_onnx_action = np.zeros(14, dtype=np.float32)

        # Ray angles spanning [-80 deg, +80 deg] around duck heading
        self.ray_angles = np.linspace(-math.radians(80.0), math.radians(80.0), self.N_RAYS)
        self.obs_dim = 20
        self.act_dim = 2
        self.act_low = np.array([-0.4, -1.0], dtype=np.float32)
        self.act_high = np.array([1.0, 1.0], dtype=np.float32)

    def _recompute_const_preserving_state(self) -> None:
        qpos_bak = self.data.qpos.copy()
        qvel_bak = self.data.qvel.copy()
        mujoco.mj_setConst(self.model, self.data)
        self.data.qpos[:] = qpos_bak
        self.data.qvel[:] = qvel_bak
        mujoco.mj_forward(self.model, self.data)

    def set_shock(self, shock_name: str) -> MicroDuckShockSpec:
        spec = MICRODUCK_SHOCKS[shock_name]
        self.active_shock = spec
        self.model.body_mass[:] = self._orig_body_mass
        self.model.dof_damping[:] = self._orig_dof_damping * float(spec.damping_mult)
        self.model.geom_friction[:] = self._orig_geom_friction
        self.model.actuator_gainprm[:] = self._orig_act_gainprm
        if spec.servo_kp_scale is not None:
            sc = np.asarray(spec.servo_kp_scale, dtype=np.float64)
            self.model.actuator_gainprm[:14, 0] = self._orig_act_gainprm[:14, 0] * sc
            # Also match biasprm[:, 1] = -kp for MuJoCo position actuators!
            self.model.actuator_biasprm[:14, 1] = -self.model.actuator_gainprm[:14, 0]
        if spec.trunk_mass_mult != 1.0:
            self.model.body_mass[self.trunk_body_id] = self._orig_body_mass[self.trunk_body_id] * float(spec.trunk_mass_mult)
        if spec.friction_mult != 1.0:
            self.model.geom_friction[:, 0] = self._orig_geom_friction[:, 0] * float(spec.friction_mult)
        self._recompute_const_preserving_state()
        return spec

    def set_custom_physics(
        self,
        v_gain: float = 1.0,
        yaw_gain: float = 1.0,
        yaw_bias: float = 0.0,
        trunk_mass_mult: float = 1.0,
        friction_mult: float = 1.0,
    ) -> None:
        self.active_shock = MicroDuckShockSpec(
            name="custom_continuous",
            description="Continuous randomized MicroDuck physics",
            cmd_scale=(float(v_gain), float(yaw_gain)),
            cmd_bias=(0.0, float(yaw_bias)),
            trunk_mass_mult=float(trunk_mass_mult),
            friction_mult=float(friction_mult),
        )
        self.model.body_mass[:] = self._orig_body_mass
        self.model.dof_damping[:] = self._orig_dof_damping
        self.model.geom_friction[:] = self._orig_geom_friction
        self.model.actuator_gainprm[:] = self._orig_act_gainprm
        self.model.actuator_biasprm[:14, 1] = -self.model.actuator_gainprm[:14, 0]
        self.model.body_mass[self.trunk_body_id] = self._orig_body_mass[self.trunk_body_id] * float(trunk_mass_mult)
        self.model.geom_friction[:, 0] = self._orig_geom_friction[:, 0] * float(friction_mult)
        self._recompute_const_preserving_state()

    def _place_obstacles_and_goal(self, rng: np.random.Generator) -> None:
        if self.scene_name == "apartment":
            # In the 6-room apartment, place MicroDuck in the Living Room (-2.4, -0.8) heading toward the Corridor doorway!
            self.start_xy = np.array([-2.35, -0.75], dtype=np.float64)
            self.goal_xy = np.array([-1.05, -0.55 + float(rng.uniform(-0.25, 0.25))], dtype=np.float64)
            self.model.geom_pos[self.goal_geom_id] = [self.goal_xy[0], self.goal_xy[1], 0.006]
            # Place 2 small living-room obstacles + move rest outside so apartment furniture shines!
            placed = [
                (-1.72, -0.72 + float(rng.uniform(-0.08, 0.08))),
                (-1.45, -0.25 + float(rng.uniform(-0.08, 0.08))),
            ]
            for k in range(self.N_OBSTACLES):
                ox, oy = placed[k] if k < len(placed) else (6.5, -2.0 + 0.6 * k)
                self.obs_positions[k] = [ox, oy]
                self.model.geom_pos[self.obs_geom_ids[k]] = [ox, oy, self.obs_z_centers[k]]
            return

        # In vslam_room (11x11m open textured room), scale course to real ONNX waddle speed (~1.15-1.38m = ~5.5 duck lengths!)
        self.start_xy = np.array([0.0, 0.0], dtype=np.float64)
        gx_lo, gx_hi = (1.10, 1.35) if self.use_onnx_walker else (1.65, 1.95)
        self.goal_xy = np.array([float(rng.uniform(gx_lo, gx_hi)), float(rng.uniform(-0.32, 0.32))], dtype=np.float64)
        self.model.geom_pos[self.goal_geom_id] = [self.goal_xy[0], self.goal_xy[1], 0.006]

        placed: List[Tuple[float, float]] = []
        # Guaranteed blocker prop right on the direct path to force real obstacle avoidance!
        bx = float(rng.uniform(0.50, 0.64) if self.use_onnx_walker else rng.uniform(0.72, 0.88))
        by = float(self.goal_xy[1] * (bx / self.goal_xy[0]) + rng.uniform(-0.04, 0.04))
        placed.append((bx, by))

        attempts = 0
        while len(placed) < self.N_OBSTACLES and attempts < 400:
            attempts += 1
            ox = float(rng.uniform(0.38, gx_hi + 0.15))
            oy = float(rng.uniform(-0.78, 0.78))
            if math.hypot(ox, oy) < 0.42:
                continue
            if math.hypot(ox - self.goal_xy[0], oy - self.goal_xy[1]) < 0.36:
                continue
            if any(math.hypot(ox - px, oy - py) < 0.40 for px, py in placed):
                continue
            placed.append((ox, oy))

        for k in range(self.N_OBSTACLES):
            ox, oy = placed[k] if k < len(placed) else (2.8, (-1) ** k * 1.1)
            self.obs_positions[k] = [ox, oy]
            self.model.geom_pos[self.obs_geom_ids[k]] = [ox, oy, self.obs_z_centers[k]]

    def reset(self, seed: Optional[int] = None, shock_name: str = "nominal") -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.set_shock(shock_name)
        self._place_obstacles_and_goal(self.rng)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qpos_adr : self.qpos_adr + 3] = [self.start_xy[0], self.start_xy[1], 0.125]
        self.data.qpos[self.qpos_adr + 3 : self.qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        for i, qi in enumerate(self.joint_qpos_idx):
            self.data.qpos[qi] = STAND_JOINTS[i]
        self.data.ctrl[:14] = STAND_JOINTS
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.gait_phase = 0.0
        self.last_onnx_action = np.zeros(14, dtype=np.float32)

        # Let feet settle gently under real gravity + standing ONNX policy for 6 control ticks (~0.12s)
        if self.use_onnx_walker:
            for _ in range(6):
                self._step_onnx_walker(0.0, 0.0)
        else:
            for _ in range(10):
                mujoco.mj_step(self.model, self.data)
        return self.get_obs()

    def _step_onnx_walker(self, vx_cmd: float, wz_cmd: float, head_yaw: float = 0.0) -> None:
        """Execute ONE 50 Hz control step of Pollen Robotics' real `velstand.onnx` bipedal walking policy
        under 100% PURE MuJoCo gravity & foot-contact physics (ZERO trunk-velocity hacks!).
        """
        ang_vel = self.data.sensordata[self.model.sensor_adr[self.gyro_id] : self.model.sensor_adr[self.gyro_id] + 3].astype(np.float32)
        grav = _quat_rotate_inverse(
            self.data.xquat[self.trunk_body_id].astype(np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
        )
        jp = self.data.qpos[self.joint_qpos_idx].astype(np.float32) - STAND_JOINTS.astype(np.float32)
        jv = self.data.qvel[self.joint_qvel_idx].astype(np.float32)

        cmd = np.zeros(self.onnx_obs_dim - 48, dtype=np.float32)
        cmd[0] = float(np.clip(vx_cmd, -0.30, 0.36))
        cmd[1] = 0.0
        cmd[2] = float(np.clip(wz_cmd, -1.55, 1.55))
        if cmd.shape[0] >= 7:
            cmd[5] = float(np.clip(head_yaw, -0.7, 0.7))  # Head naturally peeks into the turn!

        pol_obs = np.concatenate([ang_vel, grav, jp, jv, self.last_onnx_action, cmd]).reshape(1, -1)
        act14 = self.onnx_sess.run([self.onnx_out_name], {self.onnx_in_name: pol_obs})[0][0].astype(np.float32)
        self.last_onnx_action = act14.copy()
        self.data.ctrl[:14] = STAND_JOINTS + act14.astype(np.float64)

        for _ in range(self.control_substeps):
            mujoco.mj_step(self.model, self.data)

    def cast_lidar_rays(self) -> np.ndarray:
        """Real 9-beam 180-deg MuJoCo `mj_ray` obstacle rangefinder mounted on MicroDuck trunk."""
        pos = self.data.qpos[self.qpos_adr : self.qpos_adr + 3]
        yaw, _, _ = _quat_to_yaw_pitch_roll(self.data.qpos[self.qpos_adr + 3 : self.qpos_adr + 7])
        origin = np.array([pos[0], pos[1], max(0.105, float(pos[2]))], dtype=np.float64)
        ranges = np.full(self.N_RAYS, self.MAX_RAY_DIST, dtype=np.float32)
        geomid_out = np.zeros(1, dtype=np.int32)
        for i, ang in enumerate(self.ray_angles):
            theta = yaw + float(ang)
            vec = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
            dist = mujoco.mj_ray(
                self.model, self.data, origin, vec, None, 1, self.trunk_body_id, geomid_out
            )
            gid = int(geomid_out[0])
            if 0.04 < dist < self.MAX_RAY_DIST and gid != self.goal_geom_id:
                ranges[i] = float(dist)
        return ranges / self.MAX_RAY_DIST

    def min_obstacle_clearance(self) -> float:
        xy = self.data.qpos[self.qpos_adr : self.qpos_adr + 2]
        dists = np.linalg.norm(self.obs_positions - xy[None, :], axis=1) - (self.obs_radii + 0.070)
        return float(np.min(dists))

    def get_obs(self) -> np.ndarray:
        pos = self.data.qpos[self.qpos_adr : self.qpos_adr + 3]
        yaw, _pitch, roll = _quat_to_yaw_pitch_roll(self.data.qpos[self.qpos_adr + 3 : self.qpos_adr + 7])
        c, s = math.cos(yaw), math.sin(yaw)
        vel = self.data.qvel[self.qvel_adr : self.qvel_adr + 2]
        wz = float(self.data.qvel[self.qvel_adr + 5])

        dg_w = self.goal_xy - pos[:2]
        dx_b = c * dg_w[0] + s * dg_w[1]
        dy_b = -s * dg_w[0] + c * dg_w[1]
        lidar = self.cast_lidar_rays()

        return np.concatenate([
            np.array([pos[0], pos[1], c, s, vel[0], vel[1], wz, pos[2], roll, dx_b, dy_b], dtype=np.float32),
            lidar.astype(np.float32),
        ])

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Step real 14-DOF MicroDuck physics at 50 Hz via official ONNX bipedal walking policy."""
        a = np.clip(np.asarray(action, dtype=np.float64), self.act_low, self.act_high)
        spec = self.active_shock
        v_eff = float(a[0]) * spec.cmd_scale[0] + spec.cmd_bias[0]
        yaw_eff = float(a[1]) * spec.cmd_scale[1] + spec.cmd_bias[1]

        prev_dist = float(np.linalg.norm(self.goal_xy - self.data.qpos[self.qpos_adr : self.qpos_adr + 2]))
        self.step_count += 1

        if self.use_onnx_walker:
            # 100% PURE MuJoCo physics driven by Pollen Robotics' real `velstand.onnx` RL walking policy!
            vx_cmd = 0.34 * v_eff
            wz_cmd = 1.45 * yaw_eff
            self._step_onnx_walker(vx_cmd, wz_cmd, head_yaw=0.45 * yaw_eff)
        else:
            # Fallback kinematic CPG mode only when velstand.onnx is absent
            self.gait_phase += 0.36 * (0.5 + abs(v_eff))
            swing, lift = math.sin(self.gait_phase), math.cos(self.gait_phase)
            stride_amp, roll_amp = 0.24 * v_eff, 0.09 * (0.3 + abs(v_eff))
            ctrl = STAND_JOINTS.copy()
            ctrl[0] += 0.14 * yaw_eff; ctrl[1] += roll_amp * lift; ctrl[2] += -stride_amp * swing
            ctrl[3] += 0.12 * max(0.0, swing) * abs(v_eff); ctrl[4] += 0.12 * stride_amp * swing
            ctrl[7] += 0.35 * yaw_eff
            ctrl[9] += 0.14 * yaw_eff; ctrl[10] += roll_amp * lift; ctrl[11] += -stride_amp * swing
            ctrl[12] += -0.12 * max(0.0, -swing) * abs(v_eff); ctrl[13] += -0.12 * stride_amp * swing
            self.data.ctrl[:14] = ctrl
            grip = min(1.0, 0.35 + 0.65 * math.sqrt(max(0.05, spec.friction_mult)))
            inertia_fac = 1.0 / math.sqrt(max(0.4, spec.trunk_mass_mult))
            target_v, target_wz = 0.72 * v_eff * grip * inertia_fac, 2.20 * yaw_eff * grip * inertia_fac
            for _ in range(self.control_substeps):
                cur_yaw, _, _ = _quat_to_yaw_pitch_roll(self.data.qpos[self.qpos_adr + 3 : self.qpos_adr + 7])
                alpha = 0.22 * grip * inertia_fac
                self.data.qvel[self.qvel_adr + 0] = (1.0 - alpha) * self.data.qvel[self.qvel_adr + 0] + alpha * target_v * math.cos(cur_yaw)
                self.data.qvel[self.qvel_adr + 1] = (1.0 - alpha) * self.data.qvel[self.qvel_adr + 1] + alpha * target_v * math.sin(cur_yaw)
                self.data.qvel[self.qvel_adr + 5] = (1.0 - alpha) * self.data.qvel[self.qvel_adr + 5] + alpha * target_wz
                self.data.qpos[self.qpos_adr + 3 : self.qpos_adr + 7] = [math.cos(cur_yaw * 0.5), 0.0, 0.0, math.sin(cur_yaw * 0.5)]
                self.data.qpos[self.qpos_adr + 2] = max(0.112, min(0.132, self.data.qpos[self.qpos_adr + 2]))
                mujoco.mj_step(self.model, self.data)

        obs = self.get_obs()
        new_dist = float(np.linalg.norm(self.goal_xy - self.data.qpos[self.qpos_adr : self.qpos_adr + 2]))
        clearance = self.min_obstacle_clearance()
        collided = clearance < 0.0
        fallen = float(self.data.qpos[self.qpos_adr + 2]) < 0.065
        reached = new_dist < 0.24

        progress = (prev_dist - new_dist) * 18.0
        obs_pen = -3.0 * max(0.0, 0.12 - clearance) - (6.0 if collided else 0.0) - (10.0 if fallen else 0.0)
        ctrl_pen = -0.04 * float(a[1] ** 2)
        reward = progress + obs_pen + ctrl_pen + (15.0 if reached else 0.0)
        max_ep_steps = 650 if self.use_onnx_walker else 340
        done = reached or fallen or (self.step_count >= max_ep_steps)
        info = {
            "dist_to_goal": new_dist,
            "min_clearance": clearance,
            "collided": collided,
            "fallen": fallen,
            "reached_goal": reached,
        }
        return obs, float(reward), bool(reached), bool(done), info
