"""Adversarial prior on short windows of physically executed get-ups."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .mdp import unflatten_state
from .motion import CONTROL_DT
from .rotations import mv3


WINDOW = 10
MAX_HEIGHT = 0.62
LEG_GETUP_HEIGHT = 0.65


def legged_lab_task_reward(S, a, a_prev, qd_prev, torque, default_q, soft_lo, soft_hi):
    """Legged Lab G1 get-up terms, evaluated on the BPTT rollout."""
    p, R, v, w, q, qd = S
    local = R.transpose(-1, -2)
    horizontal_speed_sq = mv3(local, v)[..., :2].square().sum(-1)
    horizontal_spin_sq = mv3(local, w)[..., :2].square().sum(-1)
    gravity_tilt_sq = R[..., 2, :2].square().sum(-1)
    height_reward = (-20 * (p[..., 2] - 0.75).abs()).exp()
    stance_deviation = (q - default_q).square().sum(-1)
    standing = (5 * height_reward + 2 * (-5 * gravity_tilt_sq).exp()
                + 2 * (-5 * horizontal_speed_sq).exp() + 2 * (-2 * horizontal_spin_sq).exp()
                - 0.1 * stance_deviation)
    accel_sq = ((qd - qd_prev) / CONTROL_DT).square().sum(-1)
    rate_sq = (a - a_prev).square().sum(-1)
    limits = ((q - soft_hi).relu() + (soft_lo - q).relu()).sum(-1)
    return CONTROL_DT * (standing * (p[..., 2] > LEG_GETUP_HEIGHT)
                         - 1e-7 * accel_sq - 0.005 * rate_sq - 2e-6 * torque.square().sum(-1) - 10 * limits)


def feature_fn(kin, robot):
    points = [robot.tracked_bodies.index(f"{side}_{name}_link")
              for side in ("left", "right") for name in ("ankle_roll", "wrist_yaw")]

    def features(S):
        p, R, v, w, q, qd = S
        local = R.transpose(-1, -2)
        keypoints, _ = kin.pose(torch.eye(3, device=q.device).expand_as(R), q, points)
        return torch.cat((p[..., 2:3], R[..., 2, :], mv3(local, v), mv3(local, w),
                          q, qd, keypoints.flatten(-2)), -1)

    return features


def legged_lab_feature_fn(kin):
    has_wrist = "left_wrist_yaw_link" in kin.body_names
    upper_body = ("wrist_yaw", "shoulder_roll") if has_wrist else ("elbow_yaw", "arm_roll")
    points = [kin.body_names.index(f"{side}_{name}_link")
              for name in ("ankle_roll", *upper_body) for side in ("left", "right")]
    # Preserve the feature layout of saved G1 expert windows.
    foot_indices = [0, 3] if has_wrist else [0, 1]
    ankles = [points[i] for i in foot_indices]
    ankle_joints = torch.tensor([kin.joint_idx[i] for i in ankles], dtype=torch.long, device=kin.axes.device)

    def contact_features(p, R, qd, keypoints):
        """Training-only support features. They never enter the policy observation."""
        foot_p = keypoints[..., foot_indices, :]
        height = p[..., 2, None] + (foot_p * R[..., 2, :].unsqueeze(-2)).sum(-1)
        contact = torch.sigmoid((0.07 - height) / 0.02)
        slip = qd[..., ankle_joints].abs()
        return torch.cat((contact, height, slip), -1)

    def features(S):
        p, R, v, w, q, qd = S
        yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
        c, s = yaw.cos(), yaw.sin()
        first = c.unsqueeze(-1) * R[..., 0, :] + s.unsqueeze(-1) * R[..., 1, :]
        second = -s.unsqueeze(-1) * R[..., 0, :] + c.unsqueeze(-1) * R[..., 1, :]
        rotation = torch.stack((first, second, R[..., 2, :]), -2)[..., (0, 2)].transpose(-1, -2).flatten(-2)
        keypoints, _ = kin.pose(torch.eye(3, device=q.device).expand_as(R), q, points, all_bodies=True)
        local_velocity = mv3(R.transpose(-1, -2), v)
        support = contact_features(p, R, qd, keypoints)
        return torch.cat((p[..., 2:3], rotation, local_velocity, mv3(R.transpose(-1, -2), w),
                          q, qd, keypoints.flatten(-2), support), -1)

    return features


def windows(features, length=WINDOW):
    return features.unfold(-2, length, 1).transpose(-1, -2)


def support_rise_start(features):
    height = features[..., 0]
    return (height >= 0.18) & (height < 0.60)


def getup_pose(features):
    pelvis_height = features[..., :1]
    gravity = features[..., 1:4]
    local_ankles = features[..., -12:].reshape(*features.shape[:-1], 4, 3)[..., ::2, :]
    ankle_height = (local_ankles * gravity.unsqueeze(-2)).sum(-1).amin(-1, keepdim=True) + pelvis_height
    return torch.cat((pelvis_height / 0.15, gravity / 0.45, ankle_height / 0.12), -1)


class RecoveryAMP:
    def __init__(self, features, expert, full_getup=False, label_smoothing=0.0,
                 least_squares=False, match_pose=False, max_height=None, softplus_reward=False,
                 non_saturating_reward=False, phase_joints=0, support_rise_only=True):
        self.features = torch.compile(features)
        self.full_getup = full_getup
        self.label_smoothing = label_smoothing
        self.policy_label_softplus = math.log1p(math.exp(label_smoothing - 1))
        self.least_squares = least_squares
        self.softplus_reward = softplus_reward
        self.non_saturating_reward = non_saturating_reward
        self.max_height = max_height if full_getup or phase_joints else MAX_HEIGHT
        self.window = expert.shape[1]
        self.phase_joints = phase_joints
        self.support_rise = bool(phase_joints and not full_getup and support_rise_only)
        frames = expert.flatten(0, 1)
        self.mean = frames.mean(0)
        self.scale = frames.std(0).clamp_min(0.05)
        self.expert_pose = getup_pose(expert[:, -1]) if match_pose else None
        if phase_joints:
            # Legged Lab layout: height, rotation, root velocities, joints, keypoints, support.
            positions = torch.ones(expert.shape[-1], device=expert.device)
            positions[7:13] = 0
            positions[13 + phase_joints:13 + 2 * phase_joints] = 0
            positions[-2:] = 0  # ankle angular speeds
            self.position_features = positions
            self.expert_pose = self.phase_pose(expert[:, 0])
        self.expert = self.normalize(expert)
        discriminator_dim = self.expert.shape[-1] + (self.expert_pose.shape[-1] if phase_joints else 0)
        self.discriminator = nn.Sequential(
            nn.Linear(discriminator_dim, 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        ).to(expert.device).requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.discriminator.parameters(), lr=1e-4)
        self.stats = torch.zeros(7, device=expert.device)

    def normalize(self, clips):
        centered = (clips - self.mean) / self.scale
        if self.phase_joints:
            # Compare how a pose changes. The same initial pose conditions the expert and policy windows.
            centered = centered - centered[..., :1, :] * self.position_features
        return centered.flatten(-2)

    def phase_pose(self, frame):
        joints = frame[..., 13:13 + self.phase_joints]
        return torch.cat((frame[..., :1] / 0.12, frame[..., 1:7] / 0.65,
                          joints / (0.55 * self.phase_joints**0.5), frame[..., -4:-2] / 0.24), -1)

    def fit(self, buffer, recovery):
        if self.full_getup:
            batch = buffer.sample_windows(512, self.window, extra=("recovering",))
            valid = batch["recovering"].all(-1)
        else:
            batch = buffer.sample_windows(512, self.window, extra=("f",))
            valid = recovery[batch["f"]].all(-1)
        if self.max_height is not None:
            valid = valid & (batch["s"][:, -1, 2] < self.max_height)
        valid = valid & batch["mask"][:, -1].bool()
        states = batch["s"]
        with torch.no_grad():
            negative_features = self.features(unflatten_state(states))
            if self.support_rise:
                valid = valid & support_rise_start(negative_features[:, 0])
            count = valid.sum()
            negative = self.normalize(negative_features)
            if self.phase_joints:
                pose = self.phase_pose(negative_features[:, 0])
                ids = torch.cdist(pose, self.expert_pose).argmin(-1)
                negative = torch.cat((negative, pose), -1)
            elif self.expert_pose is None:
                ids = torch.randint(len(self.expert), (len(states),), device=states.device)
            else:
                pose = getup_pose(negative_features[:, -1])
                distances = torch.cdist(pose, self.expert_pose)
                neighbors = distances.topk(min(24, len(self.expert)), largest=False).indices
                choice = torch.randint(neighbors.shape[-1], (len(states), 1), device=states.device)
                ids = neighbors.gather(1, choice).squeeze(1)
        self.discriminator.requires_grad_(True)
        expert_windows = self.expert[ids].requires_grad_(self.least_squares)
        positive = torch.cat((expert_windows, pose), -1) if self.phase_joints else expert_windows
        expert = self.discriminator(positive).squeeze(-1)
        policy = self.discriminator(negative).squeeze(-1)
        if self.least_squares:
            expert_gradient, = torch.autograd.grad(expert.sum(), expert_windows, create_graph=True)
            label = 1 - self.label_smoothing
            loss_per_window = 0.5 * ((expert - label).square() + (policy + label).square())
            loss_per_window = loss_per_window + 5.0 * expert_gradient.square().sum(-1)
        else:
            loss_per_window = F.softplus(-expert) + F.softplus(policy) + self.label_smoothing * (expert - policy)
        loss = (loss_per_window * valid).sum() / count.clamp_min(1)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.discriminator.requires_grad_(False)
        with torch.no_grad():
            self.stats[:4].copy_(torch.stack((count, loss, (expert * valid).sum() / count.clamp_min(1),
                                              (policy * valid).sum() / count.clamp_min(1))))

    def reward(self, states, recovery):
        features = self.features(states).transpose(0, 1)
        clips = windows(features, self.window)
        inputs = self.normalize(clips)
        if self.phase_joints:
            inputs = torch.cat((inputs, self.phase_pose(clips[..., 0, :].detach())), -1)
        logits = self.discriminator(inputs).squeeze(-1).transpose(0, 1)
        valid = recovery.T.unfold(-1, self.window, 1).all(-1).T
        if self.support_rise:
            valid = valid & support_rise_start(clips[..., 0, :]).T
        if self.max_height is not None:
            valid = valid & (states[0][self.window - 1:, :, 2] < self.max_height)
        if self.phase_joints:
            style = F.softplus(logits) - self.policy_label_softplus
        elif self.non_saturating_reward:
            style = torch.sigmoid(logits)
        elif self.softplus_reward:
            style = F.softplus(logits) - 0.31326168751822286  # softplus(-1)
        elif self.least_squares:
            style = (1 - 0.25 * (logits - 1).square()).clamp_min(0)
        else:
            style = F.softplus(logits) if self.full_getup else F.logsigmoid(logits) + 0.69314718056
        bonus = torch.where(valid, style, 0)
        counts = valid.sum().clamp_min(1)
        self.stats[4].copy_(bonus.detach().sum() / counts)
        self.stats[5].copy_(torch.where(valid, logits.detach(), 0).sum() / counts)
        self.stats[6].copy_(((style.detach() > 0) & valid).sum() / counts)
        return F.pad(bonus, (0, 0, self.window - 1, 0))
