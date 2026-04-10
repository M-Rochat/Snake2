"""
Watch a trained DQN / DDQN agent play Snake.

Usage:
    python evaluate.py                                         # defaults
    python evaluate.py --checkpoint checkpoints/snake_dqn.pt
    python evaluate.py --episodes 20 --no-render
"""

import argparse

import numpy as np
import torch

from wrappers import make_env
from dqn_agent import DQNAgent


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained Snake DQN/DDQN agent")
    p.add_argument("--checkpoint", type=str, default="checkpoints/snake_dqn.pt")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--render", action="store_true", default=True)
    p.add_argument("--no-render", dest="render", action="store_false")
    return p.parse_args()


def evaluate(args):
    render_mode = "human" if args.render else None
    env = make_env(render_mode=render_mode, reward_shaping=False)

    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n

    agent = DQNAgent(obs_shape=obs_shape, n_actions=n_actions, device=args.device)
    agent.load(args.checkpoint)
    agent.online_net.eval()

    scores = []
    lengths = []

    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        total_reward = 0.0
        steps = 0
        done = False

        while not done:
            with torch.no_grad():
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(agent.device)
                action = agent.online_net(obs_t).argmax(dim=1).item()

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

        score = info.get("score", 0)
        scores.append(score)
        lengths.append(steps)
        print(f"Episode {ep:>3d} | score {score:>3d} | steps {steps:>5d} | reward {total_reward:>7.2f}")

    env.close()

    print("-" * 50)
    print(f"Mean score:  {np.mean(scores):.1f} ± {np.std(scores):.1f}")
    print(f"Max score:   {max(scores)}")
    print(f"Mean length: {np.mean(lengths):.0f}")


if __name__ == "__main__":
    evaluate(parse_args())
