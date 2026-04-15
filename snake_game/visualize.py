"""
Visualize a trained DQN / Double DQN agent playing Snake with a real-time HUD
showing Q-values and per-episode statistics.

Controls:
    Space        – pause / resume
    Left/Right   – step backward / forward (while paused)
    Up/Down      – increase / decrease playback speed
    N            – skip to next episode
    Escape       – quit

Usage:
    python visualize.py
    python visualize.py --checkpoint checkpoints/snake_dqn.pt --episodes 20 --fps 8
"""

import argparse
import sys
from dataclasses import dataclass

import numpy as np
import pygame
import torch

from snake_env import SnakeEnv
from dqn_agent import DQNAgent
from game_core.config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    CELL_SIZE,
    BG_COLOR,
    SNAKE_COLOR,
    SNAKE_HEAD_COLOR,
    FOOD_COLOR,
    TEXT_COLOR,
    GRID_WIDTH,
    GRID_HEIGHT,
)

# ── Layout ──────────────────────────────────────────────────────────────────
PANEL_WIDTH = 320
CONTROLS_HEIGHT = 70
WIN_WIDTH = SCREEN_WIDTH + PANEL_WIDTH
WIN_HEIGHT = SCREEN_HEIGHT + CONTROLS_HEIGHT
PANEL_BG = (25, 25, 35)
CONTROLS_BG = (20, 20, 30)
BAR_COLOR_ACTIVE = (80, 200, 120)
BAR_COLOR_IDLE = (60, 60, 80)
VALUE_COLOR_POS = (80, 200, 120)
VALUE_COLOR_NEG = (220, 60, 60)
DIVIDER_COLOR = (60, 60, 80)
TIMELINE_BG = (40, 40, 55)
TIMELINE_FILL = (80, 200, 120)
TIMELINE_CURSOR = (255, 255, 255)
SPEED_PRESETS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

ACTION_LABELS = ["↑ UP", "↓ DOWN", "← LEFT", "→ RIGHT"]


@dataclass
class Frame:
    """Snapshot of a single timestep for playback."""
    segments: list        # snake segments (list of tuples)
    food_pos: tuple       # food (x, y)
    q_values: np.ndarray  # Q-values for each action
    action: int           # chosen action (greedy)
    score: int
    snake_length: int
    reward: float


def parse_args():
    p = argparse.ArgumentParser(description="Visualize trained Snake DQN/DDQN agent")
    p.add_argument("--checkpoint", type=str, default="checkpoints/snake_dqn.pt")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--fps", type=int, default=8)
    return p.parse_args()


def _record_episode(agent, device):
    """Run one episode greedily and return a list of Frame objects."""
    env = SnakeEnv()
    obs, _ = env.reset()
    frames = []
    done = False

    while not done:
        with torch.no_grad():
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
            q = agent.online_net(obs_t).squeeze(0).cpu().numpy()

        action = int(np.argmax(q))
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        frames.append(Frame(
            segments=list(env.snake.segments),
            food_pos=env.food.position,
            q_values=q,
            action=action,
            score=info["score"],
            snake_length=info["snake_length"],
            reward=reward,
        ))

    env.close()
    return frames


class Visualizer:
    def __init__(self, agent, device, base_fps):
        pygame.init()
        self.surface = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
        pygame.display.set_caption("Snake DQN – Q-Value Viewer")
        self.clock = pygame.time.Clock()
        self.base_fps = base_fps

        self.font = pygame.font.SysFont("monospace", 20)
        self.font_big = pygame.font.SysFont("monospace", 30, bold=True)
        self.font_small = pygame.font.SysFont("monospace", 16)
        self.font_tiny = pygame.font.SysFont("monospace", 13)

        self.agent = agent
        self.device = device

        self.paused = False
        self.speed_idx = SPEED_PRESETS.index(1.0)
        self.cursor = 0
        self.frames = []
        self.dragging = False
        self._tl_rect = pygame.Rect(0, 0, 0, 0)

    # ── Main loop ───────────────────────────────────────────────────────────

    def run(self, n_episodes):
        all_scores = []

        for ep in range(1, n_episodes + 1):
            pygame.display.set_caption(f"Snake DQN – Recording episode {ep}…")
            self.frames = _record_episode(self.agent, self.device)
            self.cursor = 0
            self.paused = False

            score = self.frames[-1].score
            all_scores.append(score)
            print(f"Episode {ep:>3d} | score {score:>3d} | steps {len(self.frames):>5d}")

            pygame.display.set_caption("Snake DQN – Q-Value Viewer")

            action = self._playback_loop(ep, n_episodes, all_scores)
            if action == "quit":
                break

        pygame.quit()
        if all_scores:
            print("─" * 50)
            print(f"Mean score:  {np.mean(all_scores):.1f} ± {np.std(all_scores):.1f}")
            print(f"Max score:   {max(all_scores)}")

    def _playback_loop(self, ep_num, total_eps, past_scores):
        accumulator = 0.0

        while True:
            result = self._handle_events()
            if result in ("quit", "next"):
                return result

            speed = SPEED_PRESETS[self.speed_idx]
            effective_fps = max(self.base_fps * speed, 1)

            if not self.paused and not self.dragging:
                accumulator += speed
                while accumulator >= 1.0 and self.cursor < len(self.frames) - 1:
                    self.cursor += 1
                    accumulator -= 1.0
                if self.cursor >= len(self.frames) - 1:
                    self.paused = True

            f = self.frames[self.cursor]
            self._draw_game(f)
            self._draw_panel(f, self.cursor + 1, ep_num, total_eps, past_scores)
            self._draw_controls(len(self.frames))
            pygame.display.flip()
            self.clock.tick(effective_fps)

    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return "quit"
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_LEFT:
                    self.cursor = max(0, self.cursor - 1)
                    self.paused = True
                elif event.key == pygame.K_RIGHT:
                    self.cursor = min(len(self.frames) - 1, self.cursor + 1)
                    self.paused = True
                elif event.key == pygame.K_UP:
                    self.speed_idx = min(len(SPEED_PRESETS) - 1, self.speed_idx + 1)
                elif event.key == pygame.K_DOWN:
                    self.speed_idx = max(0, self.speed_idx - 1)
                elif event.key == pygame.K_n:
                    return "next"
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self._tl_rect.collidepoint(event.pos):
                    self.dragging = True
                    self.paused = True
                    self._update_cursor_from_mouse(event.pos[0])
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self.dragging = False
            if event.type == pygame.MOUSEMOTION and self.dragging:
                self._update_cursor_from_mouse(event.pos[0])
        return None

    def _update_cursor_from_mouse(self, mx):
        rel = mx - self._tl_rect.x
        frac = max(0.0, min(1.0, rel / max(self._tl_rect.width, 1)))
        self.cursor = int(frac * (len(self.frames) - 1))

    # ── Drawing helpers ─────────────────────────────────────────────────────

    def _draw_game(self, frame):
        game_area = self.surface.subsurface(pygame.Rect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT))
        game_area.fill(BG_COLOR)

        segs = frame.segments
        n = len(segs)
        cs = CELL_SIZE
        pad = 2

        for i in reversed(range(n)):
            col, row = segs[i]
            t = 1.0 - (i / max(n - 1, 1))
            r = int(SNAKE_HEAD_COLOR[0] + (SNAKE_COLOR[0] - SNAKE_HEAD_COLOR[0]) * t)
            g = int(SNAKE_HEAD_COLOR[1] + (SNAKE_COLOR[1] - SNAKE_HEAD_COLOR[1]) * t)
            b = int(SNAKE_HEAD_COLOR[2] + (SNAKE_COLOR[2] - SNAKE_HEAD_COLOR[2]) * t)
            color = (r, g, b)

            body = pygame.Rect(col * cs + pad, row * cs + pad, cs - 2 * pad, cs - 2 * pad)
            pygame.draw.rect(game_area, color, body, border_radius=6)

            if i < n - 1:
                nc, nr = segs[i + 1]
                dx, dy = nc - col, nr - row
                if abs(dx) + abs(dy) == 1:
                    t2 = 1.0 - ((i + 1) / max(n - 1, 1))
                    cr = int(SNAKE_HEAD_COLOR[0] + (SNAKE_COLOR[0] - SNAKE_HEAD_COLOR[0]) * t2)
                    cg = int(SNAKE_HEAD_COLOR[1] + (SNAKE_COLOR[1] - SNAKE_HEAD_COLOR[1]) * t2)
                    cb = int(SNAKE_HEAD_COLOR[2] + (SNAKE_COLOR[2] - SNAKE_HEAD_COLOR[2]) * t2)
                    conn_color = (cr, cg, cb)
                    if dx == 1:
                        conn = pygame.Rect(col * cs + cs - pad, row * cs + pad, 2 * pad, cs - 2 * pad)
                    elif dx == -1:
                        conn = pygame.Rect(col * cs - pad, row * cs + pad, 2 * pad, cs - 2 * pad)
                    elif dy == 1:
                        conn = pygame.Rect(col * cs + pad, row * cs + cs - pad, cs - 2 * pad, 2 * pad)
                    else:
                        conn = pygame.Rect(col * cs + pad, row * cs - pad, cs - 2 * pad, 2 * pad)
                    pygame.draw.rect(game_area, conn_color, conn)

        if n > 0:
            hc, hr = segs[0]
            cx = hc * cs + cs // 2
            cy = hr * cs + cs // 2
            if n > 1:
                dx, dy = hc - segs[1][0], hr - segs[1][1]
            else:
                dx, dy = 1, 0
            eye_r = max(cs // 8, 3)
            pupil_r = max(cs // 14, 2)
            if dx != 0:
                e1 = (cx + dx * cs // 5, cy - cs // 5)
                e2 = (cx + dx * cs // 5, cy + cs // 5)
            else:
                e1 = (cx - cs // 5, cy + dy * cs // 5)
                e2 = (cx + cs // 5, cy + dy * cs // 5)
            for ex, ey in (e1, e2):
                pygame.draw.circle(game_area, (255, 255, 255), (ex, ey), eye_r)
                pygame.draw.circle(game_area, (0, 0, 0), (ex + dx, ey + dy), pupil_r)

        fx, fy = frame.food_pos
        pygame.draw.circle(game_area, FOOD_COLOR,
                           (fx * cs + cs // 2, fy * cs + cs // 2), cs // 2 - 2)

    def _draw_panel(self, frame, step, episode, total_eps, past_scores):
        panel = self.surface.subsurface(
            pygame.Rect(SCREEN_WIDTH, 0, PANEL_WIDTH, SCREEN_HEIGHT)
        )
        panel.fill(PANEL_BG)

        x_pad = 16
        y = 16

        # ── Title ──
        txt = self.font_big.render("DQN Agent", True, TEXT_COLOR)
        panel.blit(txt, (x_pad, y)); y += 40

        # ── Episode / Step / Stats ──
        txt = self.font.render(f"Episode  {episode}/{total_eps}", True, TEXT_COLOR)
        panel.blit(txt, (x_pad, y)); y += 26
        txt = self.font.render(f"Step     {step}/{len(self.frames)}", True, TEXT_COLOR)
        panel.blit(txt, (x_pad, y)); y += 26
        txt = self.font.render(f"Score    {frame.score}", True, (80, 200, 120))
        panel.blit(txt, (x_pad, y)); y += 26
        txt = self.font.render(f"Length   {frame.snake_length}", True, TEXT_COLOR)
        panel.blit(txt, (x_pad, y)); y += 26
        r_color = VALUE_COLOR_POS if frame.reward >= 0 else VALUE_COLOR_NEG
        txt = self.font.render(f"Reward  {frame.reward:+.3f}", True, r_color)
        panel.blit(txt, (x_pad, y)); y += 36

        # ── Divider ──
        pygame.draw.line(panel, DIVIDER_COLOR, (x_pad, y), (PANEL_WIDTH - x_pad, y))
        y += 12

        # ── Q-values ──
        txt = self.font.render("Q-values  Q(s,a)", True, TEXT_COLOR)
        panel.blit(txt, (x_pad, y)); y += 28

        q = frame.q_values
        q_mean = q.mean()
        advantage = q - q_mean  # A(s,a) = Q(s,a) - mean Q

        # Zero-centred bars: scale so the largest |Q| fills half the bar area
        bar_total_w = PANEL_WIDTH - 2 * x_pad
        bar_half_w = bar_total_w // 2
        q_abs_max = max(abs(q).max(), 1e-6)
        adv_abs_max = max(abs(advantage).max(), 1e-6)

        BAR_POS = (80, 200, 120)   # green  – positive
        BAR_NEG = (220, 60, 60)    # red    – negative
        BAR_CHOSEN_BORDER = (255, 230, 80)  # gold border for chosen action
        BAR_TRACK = (40, 40, 55)

        row_h = 44  # height reserved per action

        for i in range(4):
            is_chosen = (i == frame.action)
            label_color = BAR_CHOSEN_BORDER if is_chosen else TEXT_COLOR
            marker = "▸" if is_chosen else " "

            # --- label row ---
            label_surf = self.font_small.render(
                f"{marker} {ACTION_LABELS[i]}", True, label_color
            )
            panel.blit(label_surf, (x_pad, y))

            # Q value (right-aligned in label row)
            q_val_color = VALUE_COLOR_POS if q[i] >= 0 else VALUE_COLOR_NEG
            qv_surf = self.font_small.render(f"Q={q[i]:+.3f}", True, q_val_color)
            panel.blit(qv_surf, (PANEL_WIDTH - x_pad - qv_surf.get_width(), y))
            y += 18

            # --- zero-centred Q bar ---
            track_rect = pygame.Rect(x_pad, y, bar_total_w, 10)
            pygame.draw.rect(panel, BAR_TRACK, track_rect, border_radius=3)
            # zero line
            zero_x = x_pad + bar_half_w
            pygame.draw.line(panel, (100, 100, 120), (zero_x, y), (zero_x, y + 10))

            bar_len = int((abs(q[i]) / q_abs_max) * bar_half_w)
            bar_color = BAR_POS if q[i] >= 0 else BAR_NEG
            if q[i] >= 0:
                bar_rect = pygame.Rect(zero_x, y, bar_len, 10)
            else:
                bar_rect = pygame.Rect(zero_x - bar_len, y, bar_len, 10)
            pygame.draw.rect(panel, bar_color, bar_rect, border_radius=3)

            if is_chosen:
                pygame.draw.rect(panel, BAR_CHOSEN_BORDER, track_rect, width=1, border_radius=3)

            # advantage label under the bar (right side)
            adv_color = VALUE_COLOR_POS if advantage[i] >= 0 else VALUE_COLOR_NEG
            adv_surf = self.font_tiny.render(f"A={advantage[i]:+.3f}", True, adv_color)
            panel.blit(adv_surf, (PANEL_WIDTH - x_pad - adv_surf.get_width(), y + 12))
            y += 26  # bar + advantage line + gap

        y += 8

        # ── Divider ──
        pygame.draw.line(panel, DIVIDER_COLOR, (x_pad, y), (PANEL_WIDTH - x_pad, y))
        y += 12

        # ── V(s) estimate and max Q ──
        max_q = float(q.max())
        v_color = VALUE_COLOR_POS if max_q >= 0 else VALUE_COLOR_NEG
        vm_color = VALUE_COLOR_POS if q_mean >= 0 else VALUE_COLOR_NEG
        txt = self.font_small.render(
            f"V(s)≈mean Q: ", True, TEXT_COLOR
        )
        panel.blit(txt, (x_pad, y))
        txt2 = self.font_small.render(f"{q_mean:+.3f}", True, vm_color)
        panel.blit(txt2, (x_pad + txt.get_width(), y))
        y += 22
        txt = self.font_small.render("max Q(s,·):  ", True, TEXT_COLOR)
        panel.blit(txt, (x_pad, y))
        txt2 = self.font_small.render(f"{max_q:+.3f}", True, v_color)
        panel.blit(txt2, (x_pad + txt.get_width(), y))
        y += 30

        # ── Divider ──
        pygame.draw.line(panel, DIVIDER_COLOR, (x_pad, y), (PANEL_WIDTH - x_pad, y))
        y += 12

        # ── Score history ──
        if past_scores:
            txt = self.font.render("Score History", True, TEXT_COLOR)
            panel.blit(txt, (x_pad, y)); y += 28

            chart_h = 80
            chart_w = PANEL_WIDTH - 2 * x_pad
            pygame.draw.rect(panel, (40, 40, 55), (x_pad, y, chart_w, chart_h))

            max_s = max(max(past_scores), 1)
            n = len(past_scores)
            bar_w_chart = max(2, chart_w // max(n, 1) - 1)
            for j, s in enumerate(past_scores[-min(n, chart_w // 3):]):
                bh = int((s / max_s) * (chart_h - 4))
                bx = x_pad + j * (bar_w_chart + 1)
                by = y + chart_h - bh - 2
                pygame.draw.rect(panel, BAR_COLOR_ACTIVE, (bx, by, bar_w_chart, bh))

            y += chart_h + 8
            txt = self.font_small.render(
                f"avg {np.mean(past_scores):.1f}  max {max(past_scores)}",
                True, TEXT_COLOR,
            )
            panel.blit(txt, (x_pad, y))

    def _draw_controls(self, n_frames):
        ctrl = self.surface.subsurface(
            pygame.Rect(0, SCREEN_HEIGHT, WIN_WIDTH, CONTROLS_HEIGHT)
        )
        ctrl.fill(CONTROLS_BG)

        x_pad = 16
        speed = SPEED_PRESETS[self.speed_idx]

        y_row1 = 8
        state_str = "⏸ PAUSED" if self.paused else "▶ PLAYING"
        state_color = (255, 200, 80) if self.paused else BAR_COLOR_ACTIVE
        ctrl.blit(self.font.render(state_str, True, state_color), (x_pad, y_row1))
        ctrl.blit(self.font.render(f"Speed: {speed:.2g}x", True, TEXT_COLOR), (200, y_row1))
        ctrl.blit(self.font.render(f"Frame {self.cursor + 1} / {n_frames}", True, TEXT_COLOR), (420, y_row1))

        hint = "Space:pause  ←→:step  ↑↓:speed  N:next  Esc:quit"
        ctrl.blit(self.font_tiny.render(hint, True, (120, 120, 140)), (x_pad, y_row1 + 24))

        tl_y = 48
        tl_h = 12
        tl_x = x_pad
        tl_w = WIN_WIDTH - 2 * x_pad
        self._tl_rect = pygame.Rect(tl_x, SCREEN_HEIGHT + tl_y, tl_w, tl_h)

        pygame.draw.rect(ctrl, TIMELINE_BG, (tl_x, tl_y, tl_w, tl_h), border_radius=4)

        frac = self.cursor / (n_frames - 1) if n_frames > 1 else 1.0
        fill_w = int(frac * tl_w)
        if fill_w > 0:
            pygame.draw.rect(ctrl, TIMELINE_FILL, (tl_x, tl_y, fill_w, tl_h), border_radius=4)

        cx = tl_x + fill_w
        cy = tl_y + tl_h // 2
        pygame.draw.circle(ctrl, TIMELINE_CURSOR, (cx, cy), 7)
        pygame.draw.circle(ctrl, CONTROLS_BG, (cx, cy), 4)


def main():
    args = parse_args()

    dummy_env = SnakeEnv()
    obs_shape = dummy_env.observation_space.shape
    n_actions = dummy_env.action_space.n
    dummy_env.close()

    agent = DQNAgent(obs_shape=obs_shape, n_actions=n_actions, device=args.device)
    agent.load(args.checkpoint)
    agent.online_net.eval()

    viz = Visualizer(agent, args.device, args.fps)
    viz.run(args.episodes)


if __name__ == "__main__":
    main()
