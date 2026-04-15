import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from network import QNetwork


class NStepBuffer:
    """
    Accumulates transitions and emits n-step aggregated transitions.

    For each step t, it computes:
        R_n   = r_t + γ·r_{t+1} + γ²·r_{t+2} + ... + γ^(k-1)·r_{t+k-1}
        gamma_n = γ^k
    where k = n, or the number of steps until a terminal (whichever comes first).

    Call push() after every env step; it returns a list of ready transitions.
    On episode end (done=True), all remaining buffered transitions are flushed.
    """

    def __init__(self, n, gamma):
        self.n = n
        self.gamma = gamma
        self.buf = deque()  # (obs, action, reward, next_obs, done)

    def push(self, obs, action, reward, next_obs, done):
        """Returns a (possibly empty) list of ready (obs, action, R_n, next_obs_n, done_n, gamma_n) tuples."""
        self.buf.append((obs, action, reward, next_obs, done))
        ready = []
        if done:
            while self.buf:
                ready.append(self._make_transition())
                self.buf.popleft()
        elif len(self.buf) == self.n:
            ready.append(self._make_transition())
            self.buf.popleft()
        return ready

    def _make_transition(self):
        obs0, action0 = self.buf[0][0], self.buf[0][1]
        R = 0.0
        scale = 1.0
        last_next_obs, last_done = None, False
        for _, _, r, next_obs, done in self.buf:
            R += scale * r
            scale *= self.gamma
            last_next_obs = next_obs
            last_done = done
            if done:
                break
        return obs0, action0, R, last_next_obs, last_done, scale  # scale = γ^k


class ReplayBuffer:
    """Fixed-capacity circular replay buffer."""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done, gamma_n=1.0):
        self.buffer.append((obs, action, reward, next_obs, done, gamma_n))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones, gammas_n = zip(*batch)
        return (
            np.array(obs,      dtype=np.float32),
            np.array(actions,  dtype=np.int64),
            np.array(rewards,  dtype=np.float32),
            np.array(next_obs, dtype=np.float32),
            np.array(dones,    dtype=np.float32),
            np.array(gammas_n, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class SumTree:
    """
    Binary sum-tree for O(log n) prioritized sampling.

    Leaf nodes hold individual priorities; internal nodes hold
    the sum of their subtree.  The tree has `capacity` leaves,
    stored in positions [capacity-1 .. 2*capacity-2].
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float64)
        self.data = np.empty(capacity, dtype=object)
        self.write = 0   # next leaf position to overwrite
        self.size = 0    # number of valid entries

    def _propagate(self, idx, delta):
        parent = (idx - 1) // 2
        self.tree[parent] += delta
        if parent != 0:
            self._propagate(parent, delta)

    def update(self, idx, priority):
        """Update priority for leaf at position `idx` (leaf index, 0-based)."""
        tree_idx = idx + self.capacity - 1
        delta = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        self._propagate(tree_idx, delta)

    def add(self, priority, data):
        """Add a new transition with given priority."""
        idx = self.write
        self.data[idx] = data
        self.update(idx, priority)
        self.write = (self.write + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def get(self, value):
        """
        Retrieve the leaf whose cumulative sum first exceeds `value`.
        Returns (leaf_index, priority, data).
        """
        idx = 0
        while idx < self.capacity - 1:
            left = 2 * idx + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = 2 * idx + 2
        leaf_idx = idx - self.capacity + 1
        return leaf_idx, self.tree[idx], self.data[leaf_idx]

    @property
    def total(self):
        return self.tree[0]

    def __len__(self):
        return self.size


class PrioritizedReplayBuffer:
    """
    Proportional Prioritized Experience Replay (PER) as in Rainbow.

    Priority of each transition: p_i = (|δ_i| + eps_priority)^alpha
    Importance-sampling weight:  w_i = (N * P(i))^(-beta) / max_w
    beta is annealed from beta_start → 1.0 over the course of training.

    Args:
        capacity:       Maximum number of transitions to store.
        alpha:          Exponent controlling degree of prioritization (0 = uniform).
        beta_start:     Initial IS correction exponent (annealed to 1.0).
        beta_steps:     Number of steps over which beta is annealed to 1.0.
        eps_priority:   Small constant added to priorities to ensure non-zero sampling.
    """

    def __init__(
        self,
        capacity,
        alpha=0.6,
        beta_start=0.4,
        beta_steps=200_000,
        eps_priority=1e-6,
    ):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.eps_priority = eps_priority
        self._max_priority = 1.0  # initialise new transitions with max seen priority

    def push(self, obs, action, reward, next_obs, done, gamma_n=1.0):
        priority = self._max_priority ** self.alpha
        self.tree.add(priority, (obs, action, reward, next_obs, done, gamma_n))

    def sample(self, batch_size, step):
        """
        Sample a batch of `batch_size` transitions.

        Returns:
            obs, actions, rewards, next_obs, dones  — numpy arrays
            indices                                  — leaf indices for priority updates
            weights                                  — IS correction weights (float32)
        """
        beta = min(1.0, self.beta_start + step * (1.0 - self.beta_start) / self.beta_steps)

        indices = np.empty(batch_size, dtype=np.int64)
        priorities = np.empty(batch_size, dtype=np.float64)
        transitions = []

        segment = self.tree.total / batch_size
        for i in range(batch_size):
            low, high = segment * i, segment * (i + 1)
            value = random.uniform(low, high)
            idx, priority, data = self.tree.get(value)
            indices[i] = idx
            priorities[i] = priority
            transitions.append(data)

        # IS weights
        N = len(self.tree)
        probs = priorities / self.tree.total
        weights = (N * probs) ** (-beta)
        weights /= weights.max()  # normalise so max weight = 1

        obs, actions, rewards, next_obs, dones, gammas_n = zip(*transitions)
        return (
            np.array(obs,      dtype=np.float32),
            np.array(actions,  dtype=np.int64),
            np.array(rewards,  dtype=np.float32),
            np.array(next_obs, dtype=np.float32),
            np.array(dones,    dtype=np.float32),
            np.array(gammas_n, dtype=np.float32),
            indices,
            weights.astype(np.float32),
        )

    def update_priorities(self, indices, td_errors):
        """Update priorities for sampled transitions using their new TD errors."""
        for idx, err in zip(indices, td_errors):
            priority = (abs(err) + self.eps_priority) ** self.alpha
            self._max_priority = max(self._max_priority, priority)
            self.tree.update(idx, priority)

    def __len__(self):
        return len(self.tree)


class DQNAgent:
    """
    DQN agent.  Set use_double=True for Double DQN (DDQN).

    DQN  target: R_n + γⁿ · max_a' Q_target(s_{t+n}, a')
    DDQN target: R_n + γⁿ · Q_target(s_{t+n}, argmax_a' Q_online(s_{t+n}, a'))

    Epsilon decays linearly from eps_start → eps_end over eps_decay_steps
    environment steps.  The target network is hard-updated every
    target_update_every environment steps.

    Set use_per=True to enable Prioritized Experience Replay (Rainbow).
    PER hyperparameters:
        per_alpha       — priority exponent α  (0 = uniform, 0.6 typical)
        per_beta_start  — IS correction exponent β start (annealed → 1.0)
        per_beta_steps  — annealing duration in env steps
        per_eps         — small constant added to |δ| for non-zero priorities

    Set n_step > 1 for multi-step returns (Rainbow).
    n_step hyperparameter:
        n_step          — number of steps for bootstrapped return (3 typical)
    """

    def __init__(
        self,
        obs_shape,
        n_actions,
        device="cpu",
        use_double=False,
        lr=1e-4,
        gamma=0.99,
        buffer_capacity=100_000,
        batch_size=64,
        eps_start=1.0,
        eps_end=0.005,
        eps_decay_steps=200_000,
        target_update_every=1_000,
        learn_start=10_000,
        use_per=False,
        per_alpha=0.6,
        per_beta_start=0.4,
        per_beta_steps=200_000,
        per_eps=1e-6,
        n_step=1,
    ):
        self.device = torch.device(device)
        self.n_actions = n_actions
        self.use_double = use_double
        self.use_per = use_per
        self.gamma = gamma
        self.batch_size = batch_size
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.target_update_every = target_update_every
        self.learn_start = learn_start

        self.env_steps = 0  # total environment steps taken
        self.n_step = n_step

        c, h, w = obs_shape
        self.online_net = QNetwork(c, n_actions, h, w).to(self.device)
        self.target_net = QNetwork(c, n_actions, h, w).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)

        if use_per:
            self.buffer = PrioritizedReplayBuffer(
                buffer_capacity,
                alpha=per_alpha,
                beta_start=per_beta_start,
                beta_steps=per_beta_steps,
                eps_priority=per_eps,
            )
        else:
            self.buffer = ReplayBuffer(buffer_capacity)

        self.n_step_buf = NStepBuffer(n_step, gamma) if n_step > 1 else None

    # ---- epsilon ----

    @property
    def epsilon(self):
        frac = min(self.env_steps / self.eps_decay_steps, 1.0)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    # ---- acting ----

    def select_action(self, obs_np):
        """Epsilon-greedy action selection. Increments env_steps."""
        self.env_steps += 1
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
            return self.online_net(obs_t).argmax(dim=1).item()

    # ---- training ----

    def store(self, obs, action, reward, next_obs, done):
        if self.n_step_buf is not None:
            for (o, a, R, no, d, gamma_n) in self.n_step_buf.push(obs, action, reward, next_obs, done):
                self.buffer.push(o, a, R, no, d, gamma_n)
        else:
            self.buffer.push(obs, action, reward, next_obs, done, self.gamma)

    def update(self):
        """
        Sample a mini-batch and perform one gradient step.
        Returns the loss value, or None if the buffer is not ready yet.
        """
        if len(self.buffer) < self.learn_start or len(self.buffer) < self.batch_size:
            return None

        if self.use_per:
            obs, actions, rewards, next_obs, dones, gammas_n, per_indices, is_weights = (
                self.buffer.sample(self.batch_size, self.env_steps)
            )
            is_weights_t = torch.from_numpy(is_weights).to(self.device)
        else:
            obs, actions, rewards, next_obs, dones, gammas_n = self.buffer.sample(self.batch_size)

        obs_t      = torch.from_numpy(obs).to(self.device)
        actions_t  = torch.from_numpy(actions).to(self.device)
        rewards_t  = torch.from_numpy(rewards).to(self.device)
        next_obs_t = torch.from_numpy(next_obs).to(self.device)
        dones_t    = torch.from_numpy(dones).to(self.device)
        gammas_n_t = torch.from_numpy(gammas_n).to(self.device)

        # Q(s, a) from online network
        current_q = self.online_net(obs_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q-value
        with torch.no_grad():
            if self.use_double:
                # DDQN: online selects action, target evaluates it
                best_actions = self.online_net(next_obs_t).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_obs_t).gather(1, best_actions).squeeze(1)
            else:
                # DQN: target selects and evaluates
                next_q = self.target_net(next_obs_t).max(dim=1).values

            target_q = rewards_t + gammas_n_t * next_q * (1.0 - dones_t)

        td_errors = current_q - target_q  # (batch,) — used for priority updates

        if self.use_per:
            # Weighted Huber loss: mean(w_i * L(δ_i))
            element_loss = nn.functional.smooth_l1_loss(current_q, target_q, reduction="none")
            loss = (is_weights_t * element_loss).mean()
        else:
            loss = nn.functional.smooth_l1_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 10.0)
        self.optimizer.step()

        if self.use_per:
            self.buffer.update_priorities(
                per_indices, td_errors.detach().cpu().numpy()
            )

        # Hard update target network
        if self.env_steps % self.target_update_every == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return loss.item()

    # ---- persistence ----

    def save(self, path):
        torch.save({
            "online_net": self.online_net.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "env_steps":  self.env_steps,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["online_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.env_steps = ckpt.get("env_steps", 0)
