import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from network import ActorCritic



class RolloutBuffer:
    """Stores transitions collected during one rollout phase."""

    def __init__(self):
        self.observations = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def store(self, obs, action, log_prob, reward, value, done):
        self.observations.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.rewards)


class PPOAgent:
    """
    Proximal Policy Optimization (clip variant) agent.

    Hyperparameters follow the defaults from Schulman et al. 2017.
    """

    def __init__(
        self,
        obs_shape,       # (C, H, W)
        n_actions,
        device="cpu",
        lr=2.5e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=0.01,
        value_coef=0.5,
        max_grad_norm=0.5,
        n_epochs=4,
        batch_size=64,
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size

        c, h, w = obs_shape
        self.model = ActorCritic(c, n_actions, h, w).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)

        self.buffer = RolloutBuffer()

    # ---- acting ----


    @torch.no_grad()
    def select_action(self, obs_np):
        """Pick an action given a single numpy observation. Returns (action, log_prob, value)."""
        obs = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        logits, value = self.model(obs)

        # Mask out logits for actions that would kill the snake
        invalid_actions = self.get_invalid_actions(obs_np)
        if invalid_actions is not None and 4 > len(invalid_actions) > 0:
            logits = logits.clone()
            logits[0, invalid_actions] = float('-inf')

        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return (
            action.item(),
            log_prob.item(),
            value.item(),
        )

    def get_invalid_actions(self, obs_np):
        """
        Returns a list of action indices that would kill the snake (wall or self collision).
        obs_np: numpy array of shape (4, OBS_H, OBS_W)
        """
        # Action -> (dx, dy)
        _ACTION_TO_DIR = {
            0: (0, -1),   # UP
            1: (0, 1),    # DOWN
            2: (-1, 0),   # LEFT
            3: (1, 0),    # RIGHT
        }

        obs = obs_np
        _, obs_h, obs_w = obs.shape
        center_x, center_y = obs_w // 2, obs_h // 2

        invalid_actions = []
        for action, (dx, dy) in _ACTION_TO_DIR.items():
            nx, ny = center_x + dx, center_y + dy
            # Check wall (ch 0 == 0)
            if obs[0, ny, nx] == 0.0:
                invalid_actions.append(action)
                continue
            # Check self collision (ch 2 == 1)
            if obs[2, ny, nx] == 1.0:
                invalid_actions.append(action)
                continue
        return invalid_actions


    @torch.no_grad()
    def estimate_value(self, obs_np):
        obs = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        _, value = self.model(obs)
        return value.item()

    # ---- training ----

    def compute_gae(self, last_value, last_done):
        """Compute Generalized Advantage Estimation and returns-to-go."""
        rewards = self.buffer.rewards
        values = self.buffer.values
        dones = self.buffer.dones
        n = len(rewards)

        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(n)):
            if t == n - 1:
                next_value = last_value
                next_done = last_done
            else:
                next_value = values[t + 1]
                next_done = dones[t + 1]

            delta = rewards[t] + self.gamma * next_value * (1 - next_done) - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * (1 - next_done) * last_gae
            advantages[t] = last_gae

        returns = advantages + np.array(values, dtype=np.float32)
        return advantages, returns

    def update(self, last_value, last_done):
        """Run PPO update on the collected buffer. Returns dict of loss metrics."""
        advantages, returns = self.compute_gae(last_value, last_done)

        # Convert buffer to tensors
        obs_t = torch.from_numpy(np.array(self.buffer.observations)).to(self.device)
        actions_t = torch.tensor(self.buffer.actions, dtype=torch.long, device=self.device)
        old_log_probs_t = torch.tensor(self.buffer.log_probs, dtype=torch.float32, device=self.device)
        advantages_t = torch.from_numpy(advantages).to(self.device)
        returns_t = torch.from_numpy(returns).to(self.device)

        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        n = len(self.buffer)
        indices = np.arange(n)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        num_updates = 0

        for _ in range(self.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, self.batch_size):
                end = start + self.batch_size
                batch_idx = indices[start:end]

                b_obs = obs_t[batch_idx]
                b_actions = actions_t[batch_idx]
                b_old_log_probs = old_log_probs_t[batch_idx]
                b_advantages = advantages_t[batch_idx]
                b_returns = returns_t[batch_idx]

                logits, values = self.model(b_obs)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(b_actions)
                entropy = dist.entropy().mean()

                # Policy loss (clipped surrogate)
                ratio = (new_log_probs - b_old_log_probs).exp()
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.functional.mse_loss(values.squeeze(-1), b_returns)

                # Combined loss
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                num_updates += 1

        self.buffer.clear()

        return {
            "policy_loss": total_policy_loss / num_updates,
            "value_loss": total_value_loss / num_updates,
            "entropy": total_entropy / num_updates,
        }

    # ---- persistence ----

    def save(self, path):
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
