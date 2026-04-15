"""
Evaluate the A* agent on Snake.

Usage:
    python evaluate_astar.py
    python evaluate_astar.py --episodes 20 --no-render
"""

import argparse
import numpy as np

from snake_env import SnakeEnv
from astar_agent import AStarAgent


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate A* agent on Snake")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--render", action="store_true", default=True)
    p.add_argument("--no-render", dest="render", action="store_false")
    return p.parse_args()


def evaluate(args):
    render_mode = "human" if args.render else None
    env = SnakeEnv(render_mode=render_mode)
    agent = AStarAgent()

    scores = []
    lengths = []

    for ep in range(1, args.episodes + 1):
        env.reset()
        done = False
        steps = 0
        total_reward = 0.0

        while not done:
            action = agent.select_action(env)
            _, reward, terminated, truncated, info = env.step(action)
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
