"""Local reference matching for ROBOTO ORIGIN's grounded recovery motion."""

import torch
from torch.nn.functional import smooth_l1_loss

from .rotations import mv3, quat_to_mat


class RecoveryForm:
    def __init__(self, kin, motion, clips, horizon, model):
        self.kin = kin
        self.forearms = [kin.body_names.index(f"{side}_elbow_yaw_link") for side in ("left", "right")]
        capsules = [model.geom(f"{side}_elbow_yaw_contact") for side in ("left", "right")]
        self.center = kin.axes.new_tensor([geom.pos.tolist() for geom in capsules])
        axes = kin.axes.new_tensor([geom.quat.tolist() for geom in capsules])
        self.axis = quat_to_mat(axes)[..., :, 2]
        self.size = kin.axes.new_tensor([geom.size[:2].tolist() for geom in capsules])
        self.steps = torch.arange(3, horizon + 1, 4, device=motion.device)
        self.amp_frames = {}
        starts, future = [], []
        with torch.no_grad():
            for name in clips:
                clip = motion.names.index(name)
                first, last = int(motion.clip_start[clip]), int(motion.clip_end[clip])
                frames = torch.arange(first, last + 1, device=motion.device)
                z = motion.root_p[frames, 2]
                settled = (z < 0.38) & (motion.root_v[frames, 2] > -0.25)
                if not settled.any():
                    continue
                first = int(frames[settled][0])
                frames = frames[frames >= first]
                self.amp_frames[name] = frames
                candidates = frames[::3]
                candidates = candidates[motion.root_p[candidates, 2] < 0.64]
                starts.append(self.features(motion.ref_state(candidates)))
                indices = (candidates[:, None] + self.steps).clamp_max(last)
                future.append(self.features(motion.ref_state(indices)))
        if not starts:
            raise ValueError("No settled recovery poses in the selected clips")
        self.poses = torch.cat(starts)
        self.future = torch.cat(future)
        print(f"grounded recovery form: {len(self.poses)} poses from {len(self.amp_frames)} clips", flush=True)

    def features(self, state):
        p, rotation, v, _, q, _ = state
        arm, arm_rot = self.kin.pose(rotation, q, self.forearms, all_bodies=True)
        center_z = arm[..., 2] + mv3(arm_rot, self.center)[..., 2] + p[..., 2, None]
        capsule_z = center_z - self.size[:, 0] - mv3(arm_rot, self.axis)[..., 2].abs() * self.size[:, 1]
        return torch.cat((p[..., 2:3] / 0.16, rotation[..., 2, :] / 0.55,
                          capsule_z.clamp(-0.04, 0.35) / 0.12, v[..., 2:3] / 0.9,
                          q / (0.70 * (q.shape[-1] / 5) ** 0.5)), -1)

    def loss(self, start, states, recovery):
        with torch.no_grad():
            current = self.features(start)
            # Match the settled pose across clips. Ignore vertical velocity at the initial alignment.
            match = (current[:, None, :] - self.poses[None, :, :]).square()
            distance = match[..., :6].sum(-1) + match[..., 7:].sum(-1)
            index = distance.argmin(-1)
            target = self.future[index].transpose(0, 1).contiguous()
            # Fade source-pose offsets over the first few steps to avoid a discontinuous target.
            fade = (1.0 - self.steps / 12.0).clamp_min(0)[:, None, None]
            target = target + fade * (current - self.poses[index])[None]
            valid = recovery[self.steps - 1] & recovery[:1] & (start[0][None, :, 2] < 0.65)
        predicted = self.features(tuple(state[self.steps - 1] for state in states))
        error = smooth_l1_loss(predicted, target, reduction="none", beta=0.35)
        return (error.sum(-1) * valid).sum() / valid.sum().clamp_min(1)
