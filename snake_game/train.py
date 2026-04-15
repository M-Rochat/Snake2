"""
Train a DQN or Double DQN agent to play Snake.

Usage:
    python train.py                              # DQN with defaults
    python train.py --algo ddqn                  # Double DQN
    python train.py --total-timesteps 1000000 --device cuda
    python train.py --resume checkpoints/snake_dqn.pt
"""

import argparse
import csv
import os
import time
import torch
import numpy as np

from wrappers import make_env
from dqn_agent import DQNAgent


def parse_args():
    p = argparse.ArgumentParser(description="Train DQN/DDQN on Snake")
    p.add_argument("--algo", type=str, default="ddqn", choices=["dqn", "ddqn"])
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.90)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-capacity", type=int, default=100_000)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.01)
    p.add_argument("--eps-decay-steps", type=int, default=200_000)
    p.add_argument("--target-update-every", type=int, default=1_000)
    p.add_argument("--learn-start", type=int, default=10_000,
                   help="Minimum buffer size before learning begins")
    p.add_argument("--per", action="store_true", default=True,
                   help="Enable Prioritized Experience Replay (PER / Rainbow)")
    p.add_argument("--per-alpha", type=float, default=0.6,
                   help="PER priority exponent α (0=uniform)")
    p.add_argument("--per-beta-start", type=float, default=0.4,
                   help="PER IS-weight exponent β start (annealed to 1.0)")
    p.add_argument("--per-beta-steps", type=int, default=200_000,
                   help="Steps over which β is annealed to 1.0")
    p.add_argument("--per-eps", type=float, default=1e-6,
                   help="PER small constant added to |TD-error| for non-zero priorities")
    p.add_argument("--n-step", type=int, default=3,
                   help="Multi-step return length (1 = standard 1-step, 3 typical for Rainbow)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--reward-shaping", action="store_true", default=True)
    p.add_argument("--no-reward-shaping", dest="reward_shaping", action="store_false")
    p.add_argument("--save-path", type=str, default="checkpoints/snake_dqn.pt")
    p.add_argument("--save-every", type=int, default=50_000)
    p.add_argument("--log-every", type=int, default=10_000)
    p.add_argument("--log-csv", type=str, default="logs/train_log.csv")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint to resume training from")
    return p.parse_args()


def train(args):
    env = make_env(reward_shaping=args.reward_shaping)
    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n

    agent = DQNAgent(
        obs_shape=obs_shape,
        n_actions=n_actions,
        device=args.device,
        use_double=(args.algo == "ddqn"),
        lr=args.lr,
        gamma=args.gamma,
        buffer_capacity=args.buffer_capacity,
        batch_size=args.batch_size,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        eps_decay_steps=args.eps_decay_steps,
        target_update_every=args.target_update_every,
        learn_start=args.learn_start,
        use_per=args.per,
        per_alpha=args.per_alpha,
        per_beta_start=args.per_beta_start,
        per_beta_steps=args.per_beta_steps,
        per_eps=args.per_eps,
        n_step=args.n_step,
    )

    if args.resume:
        agent.load(args.resume)
        print(f"Resumed from checkpoint: {args.resume}")

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)

    csv_exists = os.path.exists(args.log_csv) and args.resume
    csv_file = open(args.log_csv, "a" if csv_exists else "w", newline="")
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow([
            "step", "episodes", "mean_reward", "mean_score", "max_score",
            "mean_length", "loss", "epsilon", "fps"
        ])

    obs, _ = env.reset()
    total_steps = 0
    episode_reward = 0.0
    episode_length = 0
    episode_count = 0

    recent_rewards = []
    recent_lengths = []
    recent_scores = []
    recent_losses = []
    last_log_step = 0
    last_save_step = 0
    start_time = time.time()

    algo_name = "DDQN" if args.algo == "ddqn" else "DQN"
    if args.per:
        algo_name += "+PER"
    if args.n_step > 1:
        algo_name += f"+{args.n_step}step"
    print(f"Training {algo_name} on Snake | device={args.device} | total_timesteps={args.total_timesteps}")
    print(f"Obs: {obs_shape} | Actions: {n_actions} | learn_start={args.learn_start}")
    print("-" * 80)

    while total_steps < args.total_timesteps:
        action = agent.select_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        agent.store(obs, action, reward, next_obs, float(done))
        loss = agent.update()
        if loss is not None:
            recent_losses.append(loss)

        obs = next_obs
        episode_reward += reward
        episode_length += 1
        total_steps += 1

        if done:
            episode_count += 1
            recent_rewards.append(episode_reward)
            recent_lengths.append(episode_length)
            recent_scores.append(info.get("score", 0))
            episode_reward = 0.0
            episode_length = 0
            obs, _ = env.reset()

        if total_steps - last_log_step >= args.log_every and recent_rewards:
            elapsed = time.time() - start_time
            fps = total_steps / elapsed
            mean_rew   = np.mean(recent_rewards[-100:])
            mean_len   = np.mean(recent_lengths[-100:])
            mean_score = np.mean(recent_scores[-100:])
            max_score  = max(recent_scores[-100:])
            mean_loss  = np.mean(recent_losses[-1000:]) if recent_losses else float("nan")
            eps        = agent.epsilon
            print(
                f"step {total_steps:>8d} | "
                f"ep {episode_count:>5d} | "
                f"mean_rew {mean_rew:>7.2f} | "
                f"mean_score {mean_score:>5.1f} | "
                f"max_score {max_score:>3d} | "
                f"mean_len {mean_len:>6.1f} | "
                f"loss {mean_loss:>8.5f} | "
                f"eps {eps:>5.3f} | "
                f"fps {fps:>6.0f}"
            )
            csv_writer.writerow([
                total_steps, episode_count, f"{mean_rew:.4f}",
                f"{mean_score:.2f}", max_score, f"{mean_len:.1f}",
                f"{mean_loss:.6f}", f"{eps:.4f}", f"{fps:.0f}"
            ])
            csv_file.flush()
            last_log_step = total_steps

        if total_steps - last_save_step >= args.save_every:
            agent.save(args.save_path)
            last_save_step = total_steps

    agent.save(args.save_path)
    csv_file.close()
    env.close()
    print("-" * 80)
    print(f"Training complete. Model saved to {args.save_path}")


if __name__ == "__main__":
    train(parse_args())
