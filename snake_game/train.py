"""
Train a PPO agent to play Snake.

Usage:
    python train.py                         # defaults
    python train.py --total-timesteps 500000 --device cuda
    python train.py --save-path checkpoints/snake_ppo.pt
"""

import argparse
import csv
import os
import time

import numpy as np

from wrappers import make_env
from ppo_agent import PPOAgent


def parse_args():
    p = argparse.ArgumentParser(description="Train PPO on Snake")
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--rollout-steps", type=int, default=2048,
                   help="Steps to collect per rollout before each update")
    p.add_argument("--n-epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--save-path", type=str, default="checkpoints/snake_ppo.pt")
    p.add_argument("--save-every", type=int, default=50_000,
                   help="Save a checkpoint every N timesteps")
    p.add_argument("--log-every", type=int, default=10_000)
    p.add_argument("--reward-shaping", action="store_true", default=True)
    p.add_argument("--no-reward-shaping", dest="reward_shaping", action="store_false")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint to resume training from")
    p.add_argument("--log-csv", type=str, default="logs/train_log.csv",
                   help="Path to CSV file for training metrics")
    return p.parse_args()


def train(args):
    env = make_env(reward_shaping=args.reward_shaping)
    obs_shape = env.observation_space.shape  # (4, H, W)
    n_actions = env.action_space.n

    agent = PPOAgent(
        obs_shape=obs_shape,
        n_actions=n_actions,
        device=args.device,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
    )

    if args.resume:
        agent.load(args.resume)
        print(f"Resumed from checkpoint: {args.resume}")

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    # ---- CSV log setup ----
    os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)
    csv_exists = os.path.exists(args.log_csv) and args.resume
    csv_file = open(args.log_csv, "a" if csv_exists else "w", newline="")
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow([
            "step", "episodes", "mean_reward", "mean_score", "max_score",
            "mean_length", "policy_loss", "value_loss", "entropy", "fps"
        ])

    obs, info = env.reset()
    total_steps = 0
    episode_reward = 0.0
    episode_length = 0
    episode_count = 0

    # Running stats for logging
    recent_rewards = []
    recent_lengths = []
    recent_scores = []
    last_log_step = 0
    last_save_step = 0
    start_time = time.time()

    print(f"Training PPO on Snake | device={args.device} | total_timesteps={args.total_timesteps}")
    print(f"Grid: {env.unwrapped.observation_space.shape} | Obs: {obs_shape} | Actions: {n_actions}")
    print("-" * 80)

    while total_steps < args.total_timesteps:
        # ---- Collect rollout ----

        for _ in range(args.rollout_steps):
            action, log_prob, value = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.buffer.store(obs, action, log_prob, reward, value, float(done))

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
                obs, info = env.reset()

            if total_steps >= args.total_timesteps:
                break

        # ---- PPO update ----
        last_value = agent.estimate_value(obs)
        last_done = 0.0
        metrics = agent.update(last_value, last_done)

        # ---- Logging ----
        if total_steps - last_log_step >= args.log_every and recent_rewards:
            elapsed = time.time() - start_time
            fps = total_steps / elapsed
            mean_rew = np.mean(recent_rewards[-100:])
            mean_len = np.mean(recent_lengths[-100:])
            mean_score = np.mean(recent_scores[-100:])
            max_score = max(recent_scores[-100:])
            print(
                f"step {total_steps:>8d} | "
                f"episodes {episode_count:>5d} | "
                f"mean_reward {mean_rew:>7.2f} | "
                f"mean_score {mean_score:>5.1f} | "
                f"max_score {max_score:>3d} | "
                f"mean_len {mean_len:>6.1f} | "
                f"p_loss {metrics['policy_loss']:>7.4f} | "
                f"v_loss {metrics['value_loss']:>7.4f} | "
                f"entropy {metrics['entropy']:>6.3f} | "
                f"fps {fps:>6.0f}"
            )
            csv_writer.writerow([
                total_steps, episode_count, f"{mean_rew:.4f}",
                f"{mean_score:.2f}", max_score, f"{mean_len:.1f}",
                f"{metrics['policy_loss']:.6f}", f"{metrics['value_loss']:.6f}",
                f"{metrics['entropy']:.4f}", f"{fps:.0f}"
            ])
            csv_file.flush()
            last_log_step = total_steps

        # ---- Checkpoint ----
        if total_steps - last_save_step >= args.save_every:
            agent.save(args.save_path)
            last_save_step = total_steps

    # Final save
    agent.save(args.save_path)
    csv_file.close()
    env.close()
    print("-" * 80)
    print(f"Training complete. Model saved to {args.save_path}")


if __name__ == "__main__":
    train(parse_args())
