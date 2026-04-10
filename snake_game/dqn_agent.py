import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from network import QNetwork


class ReplayBuffer:
    """Fixed-capacity circular replay buffer."""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done):
        self.buffer.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return (
            np.array(obs,      dtype=np.float32),
            np.array(actions,  dtype=np.int64),
            np.array(rewards,  dtype=np.float32),
            np.array(next_obs, dtype=np.float32),
            np.array(dones,    dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    DQN agent.  Set use_double=True for Double DQN (DDQN).

    DQN  target: r + γ · max_a' Q_target(s', a')
    DDQN target: r + γ · Q_target(s', argmax_a' Q_online(s', a'))

    Epsilon decays linearly from eps_start → eps_end over eps_decay_steps
    environment steps.  The target network is hard-updated every
    target_update_every environment steps.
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
        eps_end=0.05,
        eps_decay_steps=200_000,
        target_update_every=1_000,
        learn_start=10_000,
    ):
        self.device = torch.device(device)
        self.n_actions = n_actions
        self.use_double = use_double
        self.gamma = gamma
        self.batch_size = batch_size
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.target_update_every = target_update_every
        self.learn_start = learn_start

        self.env_steps = 0  # total environment steps taken

        c, h, w = obs_shape
        self.online_net = QNetwork(c, n_actions, h, w).to(self.device)
        self.target_net = QNetwork(c, n_actions, h, w).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_capacity)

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
        self.buffer.push(obs, action, reward, next_obs, done)

    def update(self):
        """
        Sample a mini-batch and perform one gradient step.
        Returns the loss value, or None if the buffer is not ready yet.
        """
        if len(self.buffer) < self.learn_start or len(self.buffer) < self.batch_size:
            return None

        obs, actions, rewards, next_obs, dones = self.buffer.sample(self.batch_size)

        obs_t      = torch.from_numpy(obs).to(self.device)
        actions_t  = torch.from_numpy(actions).to(self.device)
        rewards_t  = torch.from_numpy(rewards).to(self.device)
        next_obs_t = torch.from_numpy(next_obs).to(self.device)
        dones_t    = torch.from_numpy(dones).to(self.device)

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

            target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        loss = nn.functional.smooth_l1_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 10.0)
        self.optimizer.step()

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
