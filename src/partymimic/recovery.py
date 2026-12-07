"""Recovery switching and training continuity after a simulated push."""
import torch


FALL_HEIGHT = 0.38
LANDING_HEIGHT = 0.50
SUPPORT_HEIGHT = 0.07
LANDING_GYRO = 1.4
LANDING_JOINT_SPEED = 1.3
SUPPORT_SPEED = 0.60
STABLE_HEIGHT = 0.66
STABLE_UP = 0.87
STABLE_GYRO = 1.5
STABLE_SPEED = 0.65


def limit_action_change(action, previous, limit):
    return torch.maximum(torch.minimum(action, previous + limit), previous - limit)


class RecoverySwitch:
    """Detect falls and standing on a flat floor using joint and IMU observations."""

    def __init__(self, kin, default_q, tracked_bodies):
        self.kin = kin
        self.default_q = default_q
        self.feet = [i for i, name in enumerate(tracked_bodies) if "_ankle_roll_" in name]
        self.body_frame = torch.eye(3, device=default_q.device)

    def feet_state(self, obs):
        j = self.default_q.numel()
        gyro = obs[:, 2 * j : 2 * j + 3]
        up = -obs[:, 2 * j + 3 : 2 * j + 6]
        ankle, _ = self.kin.pose(self.body_frame.expand(len(obs), -1, -1), obs[:, :j] + self.default_q, self.feet)
        level = (ankle * up[:, None, :]).sum(-1)
        return gyro, up, ankle, level

    def __call__(self, obs):
        gyro, up, _, level = self.feet_state(obs)
        height = -level.amin(-1) + 0.04
        fallen = (height < FALL_HEIGHT) & (up[:, 2] < 0.65)
        steady = (height > STABLE_HEIGHT) & (up[:, 2] > STABLE_UP) & (gyro.norm(dim=-1) < STABLE_GYRO)
        return fallen, steady


class RecoveryTransition(RecoverySwitch):
    """Tracking, falling, and recovery using only G1 encoder and IMU observations."""

    def __init__(self, kin, default_q, tracked_bodies, dt):
        super().__init__(kin, default_q, tracked_bodies)
        self.dt = dt
        self.reset()

    def reset(self):
        self.mode = self.count = self.previous_ankle = self.speed = None

    def step(self, obs):
        feet = self.feet_state(obs)
        if self.mode is None:
            self.previous_ankle = feet[2]
            self.mode = torch.zeros_like(obs[:, 0], dtype=torch.long)
            self.count = torch.zeros_like(self.mode)
            self.speed = torch.zeros_like(obs[:, 0])
        self.mode, self.count, self.previous_ankle, self.speed, fall, stood = self.advance(
            obs, feet, self.mode, self.count, self.previous_ankle, self.speed
        )
        return self.mode, fall, stood

    def advance(self, obs, feet, mode, count, previous_ankle, speed):
        gyro, up, ankle, level = feet
        height = -level.amin(-1) + 0.04
        # A stationary support foot has zero world velocity. Express the resulting pelvis estimate in body axes.
        stance = level.argmin(-1)
        foot_motion = (ankle - previous_ankle) / self.dt + torch.cross(gyro[:, None, :].expand_as(ankle), ankle, dim=-1)
        support_speed = foot_motion.gather(1, stance[:, None, None].expand(-1, 1, 3)).squeeze(1).norm(dim=-1)
        speed = speed.lerp(support_speed, 0.35)
        falling = mode == 1
        recovering = mode == 2
        gyro_speed = gyro.norm(dim=-1)
        joints = self.default_q.numel()
        joint_speed = obs[:, joints : 2 * joints].square().mean(dim=-1).sqrt()
        fall = (mode == 0) & (height < 0.38) & (up[:, 2] < 0.65)
        support = (level.amin(-1) < SUPPORT_HEIGHT) & (speed < SUPPORT_SPEED)
        landed = (falling & support & (height < LANDING_HEIGHT) &
                  (gyro_speed < LANDING_GYRO) & (joint_speed < LANDING_JOINT_SPEED))
        steady = (recovering & (height > STABLE_HEIGHT) & (up[:, 2] > STABLE_UP) &
                  (gyro_speed < STABLE_GYRO) & (speed < STABLE_SPEED))
        count = torch.where(landed | steady, count + 1, 0)
        getup = landed & (count >= 8)
        stood = steady & (count >= 15)
        mode = torch.where(fall, 1, torch.where(getup, 2, torch.where(stood, 0, mode)))
        count = count.masked_fill(fall | getup | stood, 0)
        return mode, count, ankle, speed, fall, stood


class ClosedLoopDrill(RecoveryTransition):
    """Push at random Mimic frames and keep that command running through recovery."""

    def __init__(self, kin, default_q, tracked_bodies, dt, n, reset_states, assist_newtons=0.0):
        super().__init__(kin, default_q, tracked_bodies, dt)
        device = default_q.device
        self.mode = torch.zeros(n, dtype=torch.long, device=device)
        self.count = torch.zeros_like(self.mode)
        self.previous_ankle = torch.zeros(n, 2, 3, device=device)
        self.speed = torch.zeros(n, device=device)
        self.push_at = torch.zeros_like(self.mode)
        self.push_window = torch.zeros_like(self.mode)
        self.good_steps = torch.zeros_like(self.mode)
        self.blend_steps = torch.zeros_like(self.mode)
        self.pending = torch.zeros_like(self.mode, dtype=torch.bool)
        self.events = torch.zeros(5, dtype=torch.long, device=device)
        self.reset_states = reset_states
        self.push_diversity = True
        self.assist_enabled = assist_newtons > 0
        if self.assist_enabled:
            self.assist_level = torch.tensor(assist_newtons, device=device)
            self.assist_force = torch.zeros(n, device=device)
            self.assist_results = torch.zeros(2, dtype=torch.long, device=device)

    def reset_worlds(self, ids, recovery, obs, command_steps, mask=None):
        available = (command_steps - 80).clamp(min=31, max=180)
        timer = 30 + (torch.rand_like(available, dtype=torch.float32) * (available - 30)).long()
        timer = torch.where(recovery | (command_steps < 111), -1, timer)
        ankle = self.feet_state(obs)[2]
        fields = ((self.push_at, timer), (self.mode, 2 * recovery.long()), (self.count, 0),
                  (self.previous_ankle, ankle), (self.speed, 0.0), (self.push_window, 0),
                  (self.good_steps, 0), (self.blend_steps, 0), (self.pending, False))
        if self.assist_enabled:
            fields += ((self.assist_force, recovery * self.assist_level),)
        for dst, value in fields:
            if mask is None:
                dst[ids] = value
            else:
                shape = (-1,) + (1,) * (dst.ndim - 1)
                dst.copy_(torch.where(mask.view(shape), value, dst))

    def advance_worlds(self, obs, elapsed, term, timeout, valid, tracking_error):
        mode, count, ankle, speed, fall, stood = self.advance(
            obs, self.feet_state(obs), self.mode, self.count, self.previous_ankle, self.speed
        )
        landed = (self.mode == 1) & (mode == 2)
        if self.assist_enabled:
            current = (self.mode == 2) & (self.assist_force == self.assist_level)
            finished = stood | timeout | ~valid
            self.assist_results.add_(torch.stack(((current & stood & valid).sum(), (current & finished).sum())))
            self.assist_force.copy_(torch.where(landed, self.assist_level, self.assist_force))
            self.assist_force.masked_fill_(mode != 2, 0)
        self.mode.copy_(mode)
        self.count.copy_(count)
        self.previous_ankle.copy_(ankle)
        self.speed.copy_(speed)
        self.blend_steps.copy_(torch.where(stood, 10, (self.blend_steps - 1).clamp_min(0)))
        self.blend_steps.masked_fill_(mode != 0, 0)
        term = term & (mode == 0) & ~stood & (self.push_window == 0) & ~self.pending
        kick = (elapsed + 1 == self.push_at) & valid & ~timeout & ~term & (mode == 0)
        self.push_window.copy_(torch.where(kick, 80, (self.push_window - 1).clamp_min(0)))
        self.pending.logical_or_(fall & valid)
        good = self.pending & (mode == 0) & (self.blend_steps == 0) & valid & (tracking_error < 0.12**2)
        self.good_steps.copy_(torch.where(good, self.good_steps + 1, 0))
        reattached = self.good_steps == 25
        self.pending.masked_fill_(reattached, False)
        self.events.add_(torch.stack(tuple(x.sum() for x in (
            kick, fall & valid, landed & valid,
            stood & valid, reattached,
        ))))
        return term, kick


class RecoveryDrill:
    def __init__(self, motion, n, replay_rate=0.0, push_diversity=False, failure_replay=0.0,
                 score_recovery=False, transition=None):
        self.motion = motion
        device = motion.device
        frames = torch.arange(motion.num_frames, device=device)
        step = frames - motion.clip_start[motion.clip_id]
        self.candidates = frames[motion.recovery & (step <= 40) & (step % 10 == 0) & (motion.root_p[:, 2] < 0.42)]
        f = self.candidates
        self.features = self.pose(motion.root_p[f], motion.root_R[f], motion.q[f]).T.contiguous()
        self.norm = self.features.square().sum(0)
        self.push_at = torch.zeros(n, dtype=torch.long, device=device)
        self.push_window = torch.zeros_like(self.push_at)
        self.resume = torch.full_like(self.push_at, -1)
        self.stable = torch.zeros_like(self.push_at)
        self.handoff = torch.zeros(n, dtype=torch.bool, device=device)
        self.push_diversity = push_diversity
        self.replay_rate = replay_rate
        if replay_rate:
            self.saved_state = torch.zeros(n, 13 + 2 * motion.q.shape[-1], device=device)
            self.saved_ref = torch.zeros_like(self.push_at)
            self.saved_command = torch.full_like(self.push_at, -1)
            self.saved_weight = torch.zeros(n, device=device)
            self.replay_events = torch.zeros(3, dtype=torch.long, device=device)
        self.failure_replay = failure_replay
        self.score_recovery = score_recovery
        self.monitor_recovery = bool(failure_replay or score_recovery)
        if self.monitor_recovery:
            self.pending = torch.zeros(n, dtype=torch.bool, device=device)
            self.follow_steps = torch.zeros_like(self.push_at)
            self.good_steps = torch.zeros_like(self.push_at)
        if score_recovery:
            self.attempt_id = torch.zeros_like(self.push_at)
            self.last_success = torch.full_like(self.push_at, -1)
            self.success_events = torch.zeros((), device=device, dtype=torch.long)
        if failure_replay:
            self.focus_clips = torch.tensor([name.startswith(("walk", "run")) for name in motion.names], device=device)
            self.retrying = torch.zeros_like(self.pending)
            self.failed_state = torch.zeros_like(self.saved_state)
            self.failed_ref = torch.zeros_like(self.saved_ref)
            self.failed_command = torch.full_like(self.saved_command, -1)
            self.failure_events = torch.zeros(3, dtype=torch.long, device=device)
        self.events = torch.zeros(3, dtype=torch.long, device=device)
        self.transition = transition
        if transition is not None:
            self.falling = torch.zeros_like(self.handoff)
            self.landing_count = torch.zeros_like(self.push_at)
            self.previous_ankle = torch.zeros(n, len(transition.feet), 3, device=device)
            self.speed = torch.zeros(n, device=device)
            self.detected_falls = torch.zeros_like(self.events[0])

    @staticmethod
    def pose(p, R, q):
        return torch.cat((2 * p[:, 2:3], R[:, 2], 0.3 * q), -1)

    def reset(self, ids):
        self.push_at[ids] = self.sample_timer(len(ids))
        self.push_window[ids] = 0
        self.resume[ids] = -1
        self.stable[ids] = 0
        self.handoff[ids] = False
        if self.transition is not None:
            self.falling[ids] = False
            self.landing_count[ids] = 0
            self.speed[ids] = 0
        if self.monitor_recovery:
            self.pending[ids] = False
            self.follow_steps[ids] = 0
            self.good_steps[ids] = 0
        if self.failure_replay:
            self.retrying[ids] = False

    def reset_masked(self, mask):
        draw = self.sample_timer(len(self.push_at))
        self.push_at.copy_(torch.where(mask, draw, self.push_at))
        self.push_window.masked_fill_(mask, 0)
        self.resume.masked_fill_(mask, -1)
        self.stable.masked_fill_(mask, 0)
        self.handoff.masked_fill_(mask, False)
        if self.transition is not None:
            self.falling.masked_fill_(mask, False)
            self.landing_count.masked_fill_(mask, 0)
            self.speed.masked_fill_(mask, 0)
        if self.monitor_recovery:
            self.pending.masked_fill_(mask, False)
            self.follow_steps.masked_fill_(mask, 0)
            self.good_steps.masked_fill_(mask, 0)
        if self.failure_replay:
            self.retrying.masked_fill_(mask, False)

    def replay(self, reset):
        use = reset & (self.saved_command >= 0)
        use &= torch.rand_like(self.saved_weight) < self.replay_rate * self.saved_weight
        state, ref, command = self.saved_state, self.saved_ref, self.saved_command
        if self.failure_replay:
            hard = reset & (self.failed_command >= 0)
            hard &= torch.rand_like(self.saved_weight) < self.failure_replay
            state = torch.where(hard[:, None], self.failed_state, state)
            ref = torch.where(hard, self.failed_ref, ref)
            command = torch.where(hard, self.failed_command, command)
            self.pending.logical_or_(hard)
            self.retrying.logical_or_(hard)
            self.failure_events[1].add_(hard.sum())
            use |= hard
        if self.score_recovery:
            self.attempt_id.add_(use)
            self.pending.logical_or_(use)
        self.resume.copy_(torch.where(use, command, self.resume))
        self.replay_events[0].add_(use.sum())
        return state, ref, use

    def sample_timer(self, n):
        low, high, probability = (30, 180, 0.85) if self.push_diversity else (65, 145, 0.65)
        timer = torch.randint(low, high, (n,), device=self.push_at.device)
        return torch.where(torch.rand(n, device=timer.device) < probability, timer, -1)

    def advance(self, state, flat_state, f, next_frame, elapsed, term, timeout, valid, tracking_error=None,
                obs=None):
        p, R, v, w, q, _ = state
        motion = self.motion
        recover = motion.recovery[f]
        remaining = motion.clip_end[motion.clip_id[f]] - next_frame
        min_remaining = 50 if self.push_diversity else 85
        push = (elapsed + 1 == self.push_at) & ~recover & ~term & ~timeout & (remaining > min_remaining)
        pushed = (self.push_window > 0) & ~recover
        self.push_window.copy_(torch.where(push, 80, (self.push_window - 1).clamp_min(0)))
        term = term & ~pushed
        fall = pushed & valid & ~timeout & (p[:, 2] < FALL_HEIGHT) & (R[:, 2, 2] < 0.65)
        if self.transition is not None:
            feet = self.transition.feet_state(obs)
            mode, count, ankle, speed, detected, _ = self.transition.advance(
                obs, feet, self.falling.long(), self.landing_count, self.previous_ankle, self.speed,
            )
            active = (pushed | self.falling) & valid & ~timeout
            fall = active & (mode == 2)
            self.detected_falls.add_((active & detected).sum())
            self.falling.copy_(active & (mode == 1))
            self.landing_count.copy_(torch.where(self.falling, count, 0))
            self.previous_ankle.copy_(ankle)
            self.speed.copy_(speed)
            term = term & ~(self.falling | fall)
        distance = self.norm - 2 * (self.pose(p, R, q) @ self.features)
        match = self.candidates[distance.argmin(-1)]
        continuing = self.resume >= 0
        live_next = self.resume.clamp(min=0)
        live_end = motion.clip_end[motion.clip_id[live_next]]
        live_next = torch.minimum(live_next + 1, live_end - 1)
        steady = ((p[:, 2] > 0.66) & (R[:, 2, 2] > 0.87)
                  & (v.norm(dim=-1) < 0.65) & (w.norm(dim=-1) < 1.5))
        self.stable.copy_(torch.where(continuing & steady, self.stable + 1, 0))
        handoff = continuing & valid & (self.stable >= 15)
        if self.monitor_recovery:
            following = self.follow_steps > 0
            good = following & valid & ~term & (tracking_error < 0.12**2)
            self.good_steps.copy_(torch.where(good, self.good_steps + 1, 0))
            reattached = self.good_steps >= 25
            failed_recovery = continuing & ~handoff & (term | timeout)
            failed_handoff = following & (term | (self.follow_steps == 1)) & ~reattached
            failed = self.pending & valid & (failed_recovery | failed_handoff)
            if self.failure_replay:
                # Archive new failures from live pushes. A retry uses its existing archive entry.
                focused = self.focus_clips[motion.clip_id[self.saved_command.clamp_min(0)]]
                archived = failed & ~self.retrying & focused
                retired = self.pending & self.retrying & reattached
                self.failed_state.copy_(torch.where(archived[:, None], self.saved_state, self.failed_state))
                self.failed_ref.copy_(torch.where(archived, self.saved_ref, self.failed_ref))
                self.failed_command.copy_(torch.where(archived, self.saved_command, self.failed_command))
                self.failed_command.masked_fill_(retired, -1)
                self.failure_events[0].add_(archived.sum())
                self.failure_events[2].add_(retired.sum())
                self.retrying.masked_fill_(fall, False)
            if self.score_recovery:
                success = self.pending & reattached
                self.last_success.copy_(torch.where(success, self.attempt_id, self.last_success))
                self.success_events.add_(success.sum())
                self.attempt_id.add_(fall)
            new_attempt = fall if self.score_recovery else fall & self.focus_clips[motion.clip_id[f]]
            self.pending.copy_((self.pending & ~(failed | reattached | (timeout & ~handoff))) | new_attempt)
            self.follow_steps.copy_(torch.where(handoff & self.pending, 50, (self.follow_steps - 1).clamp_min(0)))
        if self.replay_rate:
            # Keep the actual post-push pose and velocity. Positive chest-up is supine.
            self.saved_state.copy_(torch.where(fall[:, None], flat_state, self.saved_state))
            self.saved_ref.copy_(torch.where(fall, match, self.saved_ref))
            self.saved_command.copy_(torch.where(fall, next_frame, self.saved_command))
            weight = torch.where(R[:, 2, 0] < -0.5, 0.3, 1.0)
            self.saved_weight.copy_(torch.where(fall, weight, self.saved_weight))
            self.replay_events[1].add_((fall & (R[:, 2, 0] > 0.5)).sum())
            self.replay_events[2].add_((fall & (R[:, 2, 0].abs() <= 0.5)).sum())
        self.handoff.copy_(handoff)
        self.resume.copy_(torch.where(fall, next_frame, torch.where(continuing & ~handoff, live_next, -1)))
        next_frame = torch.where(fall, match, torch.where(handoff, live_next, next_frame))
        self.events.add_(torch.stack((push.sum(), fall.sum(), handoff.sum())))
        return next_frame, term, timeout & ~handoff, push, fall | handoff
