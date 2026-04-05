import gymnasium as gym
import numpy as np
from gymnasium import spaces

from game_core.snake import Snake
from game_core.food import Food
from game_core.config import GRID_WIDTH, GRID_HEIGHT, INITIAL_LENGTH


class SnakeEnv(gym.Env):
    """
    Gymnasium environment for the Snake game.

    Observation: float32 tensor of shape (4, OBS_H, OBS_W) where
        OBS_H = 2*GRID_HEIGHT - 1, OBS_W = 2*GRID_WIDTH - 1.
        The grid is always centred on the snake's head.

        Ch 0: out-of-map (1.0 if the cell is outside the game grid)
        Ch 1: apple position (binary)
        Ch 2: snake body mask (binary, excludes head and tail)
        Ch 3: body position gradient (Uniform gradient: 0 at tail, 1 at head (excluding head/tail))

    Action space: Discrete(4)
        - 0 = UP
        - 1 = DOWN
        - 2 = LEFT
        - 3 = RIGHT

    Reward:
        +1.0  for eating food
        -1.0  for dying (wall or self collision)
        -0.5  for attempting a 180-degree reversal
         0.0  otherwise
    """

    NUM_CHANNELS = 4
    OBS_H = 2 * GRID_HEIGHT - 1
    OBS_W = 2 * GRID_WIDTH - 1

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    # Action -> (dx, dy)
    _ACTION_TO_DIR = {
        0: (0, -1),   # UP
        1: (0, 1),    # DOWN
        2: (-1, 0),   # LEFT
        3: (1, 0),    # RIGHT
    }

    def __init__(self, render_mode=None):
        super().__init__()

        self.render_mode = render_mode

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0.0,
            high=float(max(1.0, (GRID_WIDTH * GRID_HEIGHT - 2) * 0.1)),
            shape=(self.NUM_CHANNELS, self.OBS_H, self.OBS_W),
            dtype=np.float32,
        )

        # Pre-compute coordinate grids for vectorised _get_obs
        oy, ox = np.mgrid[:self.OBS_H, :self.OBS_W]
        self._obs_ox = ox  # (OBS_H, OBS_W)
        self._obs_oy = oy

        # Lazy-init renderer only when render_mode == "human"
        self._renderer = None

        self.snake = None
        self.food = None
        self.score = 0
        self.steps = 0
        self.max_steps_without_food = GRID_WIDTH * GRID_HEIGHT * 2

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.snake = Snake()
        self.food = Food(occupied=set(self.snake.segments))
        self.score = 0
        self.steps = 0
        self._steps_since_food = 0

        obs = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return obs, info

    def step(self, action):
        assert self.action_space.contains(action), f"Invalid action {action}"

        dx, dy = self._ACTION_TO_DIR[action]
        old_dir = self.snake.direction
        self.snake.set_direction(dx, dy)
        reversed_action = (self.snake.direction == old_dir) and (dx, dy) != old_dir

        tail = self.snake.move()
        self.steps += 1
        self._steps_since_food += 1

        terminated = False
        reward = -0.001  # small time penalty to encourage efficiency

        if reversed_action:
            reward -= 0.5  # penalty for attempting a 180-degree reversal

        # Check collisions
        if self.snake.has_wall_collision() or self.snake.has_self_collision():
            terminated = True
            reward = -1.0
        elif self.snake.head == self.food.position:
            self.snake.grow(tail)
            self.food.respawn(occupied=set(self.snake.segments))
            self.score += 1
            self._steps_since_food = 0
            reward = 1.0 + 0.05 * (len(self.snake.segments) - INITIAL_LENGTH)

        # Truncate if snake idles too long
        truncated = self._steps_since_food >= self.max_steps_without_food

        obs = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            self._ensure_renderer()
            from game_core.config import FPS
            self._renderer.draw_frame(self.snake, self.food, self.score)
            self._renderer.tick(FPS)
        elif self.render_mode == "rgb_array":
            return self._render_rgb_array()

    def close(self):
        if self._renderer is not None:
            self._renderer.cleanup()
            self._renderer = None

    # ---- private helpers ----

    def _get_obs(self):
        obs = np.zeros((self.NUM_CHANNELS, self.OBS_H, self.OBS_W), dtype=np.float32)

        hx, hy = self.snake.head
        # Offset to convert world coords to obs coords: obs = world - head + center
        cx = GRID_WIDTH - 1   # center column in obs grid
        cy = GRID_HEIGHT - 1  # center row in obs grid

        # Ch 0: out-of-map mask (vectorised)
        wx = self._obs_ox - cx + hx
        wy = self._obs_oy - cy + hy
        obs[0] = ((wx < 0) | (wx >= GRID_WIDTH) | (wy < 0) | (wy >= GRID_HEIGHT)).astype(np.float32)

        # Helper to check if obs-space indices are in bounds
        def _in_obs(oy, ox):
            return 0 <= oy < self.OBS_H and 0 <= ox < self.OBS_W

        # Ch 1: apple position
        fx, fy = self.food.position
        a_oy, a_ox = fy - hy + cy, fx - hx + cx
        if _in_obs(a_oy, a_ox):
            obs[1, a_oy, a_ox] = 1.0

        # Ch 2 & 3: body (excluding head index 0 and tail index -1)
        segs = self.snake.segments
        n = len(segs)
        if n > 2:
            for idx in range(1, n - 1):
                sx, sy = segs[idx]
                ox = sx - hx + cx
                oy = sy - hy + cy
                if _in_obs(oy, ox):
                    obs[2, oy, ox] = 1.0
                    # Uniform gradient: 0 at tail, 1 at head (excluding head/tail)
                    obs[3, oy, ox] = (idx - 1) / (n - 2) if n > 2 else 0.0

        return obs

    def _get_info(self):
        return {
            "score": self.score,
            "snake_length": len(self.snake.segments),
            "steps": self.steps,
        }

    def _ensure_renderer(self):
        if self._renderer is None:
            from game_core.renderer import Renderer
            self._renderer = Renderer()

    def _render_rgb_array(self):
        """Return an RGB numpy array of the current frame."""
        from game_core.config import SCREEN_WIDTH, SCREEN_HEIGHT, CELL_SIZE, BG_COLOR, SNAKE_COLOR, SNAKE_HEAD_COLOR, FOOD_COLOR

        frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), BG_COLOR, dtype=np.uint8)

        for i, (col, row) in enumerate(self.snake.segments):
            color = SNAKE_HEAD_COLOR if i == 0 else SNAKE_COLOR
            y0, y1 = row * CELL_SIZE, (row + 1) * CELL_SIZE
            x0, x1 = col * CELL_SIZE, (col + 1) * CELL_SIZE
            frame[y0:y1, x0:x1] = color

        fx, fy = self.food.position
        y0, y1 = fy * CELL_SIZE, (fy + 1) * CELL_SIZE
        x0, x1 = fx * CELL_SIZE, (fx + 1) * CELL_SIZE
        frame[y0:y1, x0:x1] = FOOD_COLOR

        return frame
