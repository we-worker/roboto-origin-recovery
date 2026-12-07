"""ROBOTO ORIGIN with the official GMR kinematics and initial simulation controls."""

import os
import re
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.motion import load_npz
from partymimic.robot import RobotSpec

_REPO = Path(__file__).resolve().parents[3]
_ASSETS = Path(os.environ.get("PARTYMIMIC_RPO_ASSETS", _REPO.parent / "GMR-RoboParty/assets/rpo"))
MJCF_PATH = str((_ASSETS / "rpo.xml").resolve())
MOTION_DIR = str(_REPO.parent / "datasets/roboto-origin-recovery-train")

# Initial simulation gains and torque limits, not hardware tuning.
# (target names, stiffness, damping, effort limit)
ACTUATORS = (
    (".*_(thigh_(pitch|roll)|knee)_joint", 120.0, 7.5, 120.0),
    (".*_thigh_yaw_joint|torso_joint", 50.0, 3.0, 65.0),
    (".*_ankle_(pitch|roll)_joint", 40.0, 2.5, 55.0),
    (".*_arm_(pitch|roll)_joint", 32.0, 2.0, 38.0),
    (".*_(arm_yaw|elbow_(pitch|yaw))_joint", 22.0, 1.3, 28.0),
)
DEFAULT_JOINT_POS = {
    ".*_thigh_pitch_joint": -0.22,
    ".*_knee_joint": 0.44,
    ".*_ankle_pitch_joint": -0.22,
    "left_arm_roll_joint": 0.14,
    "right_arm_roll_joint": -0.14,
    ".*_elbow_pitch_joint": 0.32,
}
TRACKED_BODIES = (
    "base_link", "left_thigh_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_thigh_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_arm_roll_link", "left_elbow_pitch_link", "left_elbow_yaw_link",
    "right_arm_roll_link", "right_elbow_pitch_link", "right_elbow_yaw_link",
)


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(MJCF_PATH)
    # PartyMimic provides the scene floor and position actuators.
    spec.delete(spec.geom("ground"))
    actuator_sensors = (mujoco.mjtSensor.mjSENS_ACTUATORPOS, mujoco.mjtSensor.mjSENS_ACTUATORVEL,
                        mujoco.mjtSensor.mjSENS_ACTUATORFRC)
    for sensor in list(spec.sensors):
        if sensor.type in actuator_sensors:
            spec.delete(sensor)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for geom in spec.geoms:
        if geom.contype:
            geom.conaffinity = 0

    # Floor contacts fitted within the dimensions of the official visual meshes.
    spec.body("torso_link").add_geom(
        name="torso_contact", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(-0.014, 0.0, 0.11),
        size=(0.088, 0.109, 0.117), contype=1, conaffinity=0, group=3,
    )
    for side, sign in (("left", 1), ("right", -1)):
        for link, ends, radius in (
            ("knee", (0, -0.012 * sign, -0.01, 0, -0.012 * sign, -0.25), 0.036),
            ("arm_pitch", (-0.005, 0.015 * sign, 0, -0.005, 0.054 * sign, 0), 0.028),
            ("arm_yaw", (0, 0, -0.025, 0, 0, -0.178), 0.030),
            ("elbow_pitch", (0.003, 0, 0, 0.037, -0.018 * sign, 0), 0.018),
            ("elbow_yaw", (0.020, 0, 0, 0.106, 0, 0), 0.030),
        ):
            spec.body(f"{side}_{link}_link").add_geom(
                name=f"{side}_{link}_contact", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                fromto=ends, size=(radius, 0, 0), contype=1, conaffinity=0, group=3,
            )
    return spec


def get_robot_cfg() -> EntityCfg:
    actuators = tuple(
        BuiltinPositionActuatorCfg(target_names_expr=(pattern,), stiffness=kp, damping=kd, effort_limit=limit)
        for pattern, kp, kd, limit in ACTUATORS
    )
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.68), joint_pos=DEFAULT_JOINT_POS,
                                             joint_vel={".*": 0.0}),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.9),
    )


# Match the GMR NPZ joint order and the existing PartyMimic action scaling convention.

if not Path(MJCF_PATH).is_file():
    raise FileNotFoundError(f"Missing {MJCF_PATH}; set PARTYMIMIC_RPO_ASSETS to the GMR assets/rpo directory")
_model = mujoco.MjModel.from_xml_path(MJCF_PATH)
JOINT_NAMES = tuple(_model.joint(i).name for i in range(_model.njnt)
                    if _model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE)
ACTION_SCALE = {
    name: 0.25 * limit / kp
    for pattern, kp, _, limit in ACTUATORS
    for name in JOINT_NAMES if re.fullmatch(pattern, name)
}
# All pitch axes (including knees) are +Y. Yaw and roll axes lie in the XZ plane.
MIRROR_SIGN = tuple(1.0 if abs(_model.joint(name).axis[1]) > 0.999 else -1.0 for name in JOINT_NAMES)

SPEC = RobotSpec(
    name="rpo",
    mjcf_path=MJCF_PATH,
    joint_names=JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES,
    default_joint_pos=DEFAULT_JOINT_POS,
    action_scale=ACTION_SCALE,
    com_body="torso_link",
    com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    robot_cfg=get_robot_cfg,
    motion_dir=MOTION_DIR,
    motion_glob="*.npz",
    load_motion=load_npz,
    mirror_sign=MIRROR_SIGN,
)
