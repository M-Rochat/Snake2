import gymnasium as gym
import numpy as np


class DirectionRewardShaping(gym.Wrapper):
    """
    Add a small reward for moving closer to the food and a small
    penalty for moving away.  Helps early exploration.
    """

    def __init__(self, env, approach_reward=0.002, retreat_penalty=-0.002):
        super().__init__(env)
        self.approach_reward = approach_reward
        self.retreat_penalty = retreat_penalty
        self._prev_dist = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_dist = self._manhattan()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not terminated:
            cur_dist = self._manhattan()
            if cur_dist < self._prev_dist:
                reward += self.approach_reward
            elif cur_dist > self._prev_dist:
                reward += self.retreat_penalty
            self._prev_dist = cur_dist
        return obs, reward, terminated, truncated, info

    def _manhattan(self):
        hx, hy = self.env.unwrapped.snake.head
        fx, fy = self.env.unwrapped.food.position
        return abs(hx - fx) + abs(hy - fy)


def make_env(render_mode=None, reward_shaping=True):
    """Factory that creates and wraps the Snake environment."""
    from snake_env import SnakeEnv

    env = SnakeEnv(render_mode=render_mode)
    if reward_shaping:
        env = DirectionRewardShaping(env)
    return env
