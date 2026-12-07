"""Preview ROBOTO ORIGIN recovery and whole-body tracking in Viser."""
import argparse
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import time
import xml.etree.ElementTree as ET

import mujoco
from mjviser.conversions import merge_geoms
import numpy as np
import torch
import viser

from partymimic import networks
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.mirror import Mirror
from partymimic.motion import CONTROL_DT, MotionLib
from partymimic.networks import Policy, policy_kwargs
from partymimic.recovery import RecoveryTransition
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_quat

MOTION = "walk4_subject1"
TRAINING_SET = "起身训练集"
REFERENCE_COLOR = (65, 145, 255)
PRESET_START = 0
PRESET_PUSH_AT = 75
PRESET_DELTA = (0.0, 4.2)


class RecoveryDemo:
    def __init__(self, checkpoint, data_root, num_envs=1, retry=True):
        device = "cuda:0"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        args = saved["args"]
        torch.manual_seed(args["seed"])
        torch.backends.cuda.matmul.allow_tf32 = True
        networks.AMP_DTYPE = None
        robot = self.robot = get_robot(args["robot"])
        if robot.name != "rpo":
            raise ValueError("This viewer requires a ROBOTO ORIGIN checkpoint")
        kin = Kinematics(robot, device)
        train_dir = data_root / "roboto-origin-recovery-train"
        self.datasets = {
            label: {path.stem: path.resolve() for path in sorted(directory.glob(robot.motion_glob))}
            for label, directory in (
                (TRAINING_SET, train_dir),
                ("LAFAN1 完整片段", data_root / "roboto-origin-lafan1"),
                ("起身示例", data_root / "roboto-origin-getup"),
                ("G1 同源起身示范", data_root / "roboto-origin-g1-getup"),
            ) if directory.is_dir()
        }
        self.datasets = {label: clips for label, clips in self.datasets.items() if clips}
        self.preset_dataset = next(
            (name for name, clips in self.datasets.items() if MOTION in clips), None
        )
        if self.preset_dataset is None:
            raise ValueError(f"Missing {MOTION}.npz in {data_root}; see docs/roboto-origin.md")
        files = list(dict.fromkeys(path for clips in self.datasets.values() for path in clips.values()))
        self.clip_ids = {path: idx for idx, path in enumerate(files)}
        self.motion = motion = MotionLib([str(path) for path in files], kin, device, robot.load_motion)
        motion.set_interface(args["interface"], robot.tracked_bodies, args["obs_err"])
        default_q = torch.tensor(robot.default_joint_pos_list(), device=device)
        mdp = MDP(kin, motion, default_q, XiLayout(robot, device).dim, robot.sensing)
        self.sim = TrackingSim(make_sim(robot), num_envs, robot, motion, mdp, device, eval_mode=True)
        power_limit = args.get("joint_power_limit", 0.0)
        self.sim.set_recovery_power_limit(power_limit, all_phases=bool(power_limit))
        self.switch = RecoveryTransition(kin, default_q, robot.tracked_bodies, CONTROL_DT)
        self.history_size, self.goal_frames = args["hist"], args["goal_frames"]
        self.policy = Policy(
            mdp.obs_dim, motion.goal_dim(self.goal_frames), robot.num_joints, hist=self.history_size,
            enc_hidden=tuple(map(int, args["enc_hidden"].split(","))),
            dec_hidden=tuple(map(int, args["dec_hidden"].split(","))),
            **policy_kwargs(args, robot),
        ).to(device).eval()
        self.policy.load_state_dict(saved["pi"])
        self.ids = torch.arange(num_envs, device=device)
        self.retry = torch.as_tensor(retry, device=device).expand(num_envs)
        self.mirror = Mirror(robot, {}, device) if self.retry.any() else None
    def reset(self, offset, dataset=None, name=MOTION):
        dataset = self.preset_dataset if dataset is None else dataset
        clip = self.clip_ids[self.datasets[dataset][name]]
        self.start, self.end = int(self.motion.clip_start[clip]), int(self.motion.clip_end[clip])
        self.command = torch.zeros_like(self.ids) + self.start + offset
        self.sim.reset(self.ids, self.command)
        self.switch.reset()
        self.history = None
        self.stable = torch.zeros_like(self.ids)
        self.good_steps = torch.zeros_like(self.ids)
        self.recovery_steps = torch.zeros_like(self.ids)
        self.stalled_steps = torch.zeros_like(self.ids)
        self.retry_steps = torch.zeros_like(self.ids)
        self.previous_action = torch.zeros_like(self.sim.a_prev)
        self.fell = self.ids < 0
        self.recovering = self.fell.clone()
        self.stood = self.fell.clone()
        self.resumed = self.fell.clone()

    def push(self, delta, mask=None):
        root_xy = self.sim.robot.indexing.free_joint_v_adr[:2]
        if mask is not None:
            delta = self.sim.alpha.new_tensor(delta) * mask[:, None]
        else:
            delta = torch.as_tensor(delta, device=self.sim.device, dtype=self.sim.alpha.dtype)
        self.sim.sim.data.qvel[:, root_xy] += delta

    def retry_stalled_recovery(self, action, pos, vel, gyro, joint_speed):
        self.recovery_steps = torch.where(self.recovering, self.recovery_steps + 1, 0)
        grounded = (self.recovering & (pos[:, 2] < 0.30) &
                    (vel.norm(dim=-1) < 0.10) & (gyro.norm(dim=-1) < 0.35) &
                    (joint_speed.square().mean(-1) < 0.16))
        self.stalled_steps = torch.where(grounded, self.stalled_steps + 1, 0)
        begin = self.retry & (self.recovery_steps >= 60) & (self.stalled_steps >= 25)
        retrying = self.recovering & ((self.retry_steps > 0) | begin)
        self.retry_steps = torch.where(retrying, self.retry_steps + 1, 0)
        if not retrying.any():
            return action

        # Reflect only the proprioception consumed by the recovery branch.
        joints = self.sim.J
        angles, speeds, gyro, gravity, previous = self.history[..., :3 * joints + 6].split(
            (joints, joints, 3, 3, joints), dim=-1)
        offset = self.sim.default_q
        scale = self.sim.alpha
        mirrored = self.history.clone()
        mirrored[..., :3 * joints + 6] = torch.cat((
            self.mirror.joints(angles + offset) - offset,
            self.mirror.joints(speeds),
            -(gyro @ self.mirror.M),
            gravity @ self.mirror.M,
            self.mirror.joints(previous * scale + offset).sub(offset) / scale,
        ), dim=-1)
        target = self.policy.recover(mirrored) * scale + offset
        reflected_action = (self.mirror.joints(target) - offset) / scale
        mix = (self.retry_steps / 10).clamp(0, 1)
        return torch.lerp(action, reflected_action, mix[:, None])

    def step(self):
        sim = self.sim
        sim.f.copy_(self.command)
        obs = sim.observe()
        mode, fall, _ = self.switch.step(obs)
        # Match the checkpoint's training handoff: use 15 stable base states before resuming the command.
        pos, rot, vel, gyro, joints, joint_speed = sim.state()
        steady = ((pos[:, 2] > 0.66) & (rot[:, 2, 2] > 0.87)
                  & (vel.norm(dim=-1) < 0.65) & (gyro.norm(dim=-1) < 1.5))
        recovering = (mode == 2) | self.recovering
        self.stable = torch.where(recovering & steady, self.stable + 1, 0)
        stood = recovering & (self.stable >= 15)
        self.recovering = recovering & ~stood
        self.switch.mode.masked_fill_(self.recovering, 2)
        self.switch.mode.masked_fill_(stood, 0)
        self.switch.count.masked_fill_(self.recovering | stood, 0)
        self.fell |= fall
        self.stood = (self.stood | stood) & ~fall
        self.resumed &= ~fall
        obs = obs.unsqueeze(1)
        fresh = obs.expand(-1, self.history_size, -1)
        self.history = fresh if self.history is None else torch.where(
            stood[:, None, None], fresh, torch.cat((self.history[:, 1:], obs), dim=1))
        goal = self.motion.goal(sim.f, self.goal_frames)
        action = self.policy(self.history, goal, recovery=self.recovering.float())
        if self.mirror is not None:
            action = self.retry_stalled_recovery(action, pos, vel, gyro, joint_speed)
        action = torch.where((mode == 1)[:, None], obs[:, 0, :sim.J] / sim.alpha, action)
        self.previous_action = action.clamp(-20, 20)
        out = sim.step_core(self.previous_action)
        tracking = (~self.recovering & (mode != 1) & ~out["term"] & (out["terms"]["e_body_pos"] < 0.12**2))
        self.good_steps = torch.where(self.stood & tracking, self.good_steps + 1, 0)
        self.resumed |= self.good_steps >= 25
        self.command = (self.command + 1).clamp(max=self.end - 1)
        return fall, mode == 1, self.recovering, stood, self.resumed


class UrdfVisual:
    def __init__(self, server, robot):
        path = Path(robot.mjcf_path).with_suffix(".urdf").resolve()
        xml = ET.parse(path).getroot()
        ET.SubElement(ET.SubElement(xml, "mujoco"), "compiler", {
            "discardvisual": "false", "fusestatic": "false", "strippath": "false", "meshdir": str(path.parent),
        })
        self.model = model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mujoco.MjData(model)
        self.root = server.scene.add_frame("/robot", show_axes=False)
        self.reference = server.scene.add_frame("/reference", show_axes=False)
        joint_names = {model.joint(i).name for i in range(model.njnt)}
        if joint_names != set(robot.joint_names) or model.nq != robot.num_joints:
            raise ValueError("URDF joints do not match the policy")
        self.qpos_ids = [int(model.joint(name).qposadr[0]) for name in robot.joint_names]
        self.links = []
        for geom in range(model.ngeom):
            if model.geom_contype[geom] != 0:
                continue
            body = int(model.geom_bodyid[geom])
            link = model.body(body).name
            mesh = merge_geoms(model, [geom])
            handle = server.scene.add_mesh_trimesh(f"/robot/{link}", mesh)
            reference_handle = server.scene.add_mesh_simple(
                f"/reference/{link}", mesh.vertices, mesh.faces, color=REFERENCE_COLOR,
                opacity=0.28, cast_shadow=False, receive_shadow=False,
            )
            self.links.append((body, handle, reference_handle))
        if len(self.links) != len(xml.findall("link/visual")):
            raise ValueError("Some URDF visual meshes were omitted")
        print(f"URDF loaded: {path}, {len(self.links)} meshes, {len(self.qpos_ids)} joints", flush=True)

    def draw(self, pos, quat, joints, *, reference=False):
        root = self.reference if reference else self.root
        root.position = pos
        root.wxyz = quat
        self.data.qpos[self.qpos_ids] = joints
        mujoco.mj_kinematics(self.model, self.data)
        for body, policy_handle, reference_handle in self.links:
            handle = reference_handle if reference else policy_handle
            handle.position = self.data.xpos[body].copy()
            handle.wxyz = self.data.xquat[body].copy()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--checkpoint", type=Path, default=repo / "weights/roboto-origin-recovery.pt")
    parser.add_argument("--data-root", type=Path, default=repo.parent / "datasets")
    parser.add_argument("--assets-dir", type=Path, help="Directory containing rpo.xml, rpo.urdf and meshes/")
    parser.add_argument("--retry-stalled", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.assets_dir:
        os.environ["PARTYMIMIC_RPO_ASSETS"] = str(args.assets_dir.resolve())
    demo = RecoveryDemo(args.checkpoint, args.data_root, retry=args.retry_stalled)
    server = viser.ViserServer(host=args.host, port=args.port, label="ROBOTO ORIGIN · 倒地起身")
    server.initial_camera.position = (1.9, -2.5, 1.55)
    server.initial_camera.look_at = (0.0, 0.0, 0.56)
    server.initial_camera.up = (0.0, 0.0, 1.0)
    server.scene.add_grid("/ground", infinite_grid=True, fade_distance=12.0, plane_opacity=1.0)
    visual = UrdfVisual(server, demo.robot)
    dataset_menu = server.gui.add_dropdown("动作数据集", options=tuple(demo.datasets), initial_value=demo.preset_dataset)
    clip_menu = server.gui.add_dropdown("参考动作", options=tuple(demo.datasets[demo.preset_dataset]), initial_value=MOTION)
    status = server.gui.add_text("状态", initial_value="就绪", disabled=True)
    preset_button = server.gui.add_button("复现推倒起身")
    reset_button = server.gui.add_button("从头开始")
    push_button = server.gui.add_button("推一下")
    play = server.gui.add_checkbox("播放", initial_value=False)
    speed = server.gui.add_dropdown("播放速度", options=("0.25×", "0.5×", "1×"), initial_value="1×")
    show_reference = server.gui.add_checkbox("显示半透明参考动作", initial_value=True)
    show_path = server.gui.add_checkbox("显示目标轨迹", initial_value=True)
    global_reference = server.gui.add_checkbox("保留参考全局位移", initial_value=False)
    follow = server.gui.add_checkbox("相机跟随", initial_value=True)
    commands = SimpleQueue()
    for button, command in ((preset_button, "preset"), (reset_button, "walk"), (push_button, "push")):
        button.on_click(lambda _, command=command: commands.put(command))
    rng = np.random.default_rng()
    demo.reset(PRESET_START)
    ref_pos = demo.motion.root_p.cpu().numpy()
    ref_quat = mat_to_quat(demo.motion.root_R).cpu().numpy()
    ref_joints = demo.motion.q.cpu().numpy()
    previous_offset = np.zeros(3)

    def path_points(first_frame, last_frame):
        points = ref_pos[list(range(first_frame, last_frame, 5)) + [last_frame]].copy()
        points[:, :2] -= points[0, :2].copy()
        points[:, 2] = 0.012
        return np.stack((points[:-1], points[1:]), axis=1)

    origin = ref_pos[demo.start + PRESET_START, :2]
    trajectory = server.scene.add_line_segments(
        "/target_trajectory", path_points(demo.start + PRESET_START, demo.end - 1), REFERENCE_COLOR,
        thickness=3.0, thickness_units="screen",
    )

    @server.on_client_connect
    def place_camera(client):
        if follow.value:
            client.camera.position += previous_offset

    def draw(frame):
        nonlocal previous_offset
        pos, rot, _, _, joints, _ = demo.sim.state()
        values = torch.cat((pos, mat_to_quat(rot), joints), dim=-1)[0].cpu().numpy()
        values[:2] -= origin
        offset = np.array([values[0], values[1], 0.0])
        with server.atomic():
            visual.draw(values[:3], values[3:7], values[7:])
            visual.reference.visible = show_reference.value
            trajectory.visible = show_path.value
            if show_reference.value:
                target_pos = ref_pos[frame].copy()
                target_pos[:2] = target_pos[:2] - origin if global_reference.value else values[:2]
                visual.draw(target_pos, ref_quat[frame], ref_joints[frame], reference=True)
            if follow.value:
                for client in server.get_clients().values():
                    client.camera.position += offset - previous_offset
        previous_offset = offset

    active_dataset, active_clip = demo.preset_dataset, MOTION
    draw(int(demo.command.item()))
    display_options = (show_reference.value, show_path.value, global_reference.value)
    tick = 0
    scheduled = False
    phase = "就绪"
    try:
        while True:
            began = time.monotonic()
            try:
                command = commands.get_nowait()
            except Empty:
                command = None
            if command == "preset":
                dataset_menu.value = demo.preset_dataset
            selected_dataset = dataset_menu.value
            if selected_dataset != active_dataset:
                clip_menu.options = tuple(demo.datasets[selected_dataset])
            if command == "preset":
                clip_menu.value = MOTION
            selected_clip = clip_menu.value
            if selected_clip not in demo.datasets[selected_dataset]:
                selected_clip = clip_menu.options[0]
                clip_menu.value = selected_clip
            selection_changed = (selected_dataset, selected_clip) != (active_dataset, active_clip)
            if selection_changed or command in ("preset", "walk"):
                scheduled = command == "preset"
                start_offset = PRESET_START if scheduled else 0
                active_dataset, active_clip = selected_dataset, selected_clip
                demo.reset(start_offset, active_dataset, active_clip)
                first_frame = demo.start + start_offset
                origin = ref_pos[first_frame, :2]
                trajectory.points = path_points(first_frame, demo.end - 1)
                tick = 0
                phase = ""
                play.value = True
                draw(first_frame)
                status.value = "就绪"
                print(f"clip: {active_clip} ({active_dataset})", flush=True)
            elif command == "push":
                angle = rng.uniform(-np.pi, np.pi)
                delta = 4.2 * np.array([np.cos(angle), np.sin(angle)])
                demo.push(delta)
                print(f"manual push: {active_dataset}/{active_clip} frame={tick} delta={delta.tolist()}", flush=True)
                play.value = True
            options = (show_reference.value, show_path.value, global_reference.value)
            if options != display_options:
                display_options = options
                draw(int(demo.command.item()))
            if not (play.value and server.get_clients()):
                time.sleep(0.04)
                continue
            if scheduled and tick == PRESET_PUSH_AT:
                demo.push(PRESET_DELTA)
                print(f"preset push at {tick * CONTROL_DT:.2f}s", flush=True)
                scheduled = False
            fall, falling, recovering, stood, resumed = demo.step()
            now = ("等待落稳" if falling.item() else "换侧撑地重试" if demo.retry_steps.item() else "自主起身" if recovering.item()
                   else "已接回全身跟踪" if resumed.item() else "已站稳 · 正在接回跟踪" if demo.stood.item()
                   else "全身跟踪")
            phase_changed = now != phase
            if phase_changed:
                print(f"{now} at {tick * CONTROL_DT:.2f}s", flush=True)
                phase = now
            frame = int(demo.command.item())
            draw(frame)
            tick += 1
            if tick % 5 == 0 or phase_changed:
                status.value = f"{phase} · {tick * CONTROL_DT:.2f} 秒"
            if frame >= demo.end - 1:
                play.value = False
            rate = float(speed.value.removesuffix("×"))
            time.sleep(max(0.0, CONTROL_DT / rate - (time.monotonic() - began)))
    finally:
        server.stop()


if __name__ == "__main__":
    main()
