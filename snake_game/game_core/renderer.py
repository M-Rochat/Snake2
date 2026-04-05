import pygame
from .config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    CELL_SIZE,
    BG_COLOR,
    SNAKE_COLOR,
    SNAKE_HEAD_COLOR,
    FOOD_COLOR,
    TEXT_COLOR,
    TITLE,
)


class Renderer:
    def __init__(self):
        pygame.init()
        self.surface = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption(TITLE)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("monospace", 24)
        self.big_font = pygame.font.SysFont("monospace", 48, bold=True)

    def draw_frame(self, snake, food, score):
        self.surface.fill(BG_COLOR)
        self._draw_snake(snake)
        self._draw_food(food)
        self._draw_score(score)
        pygame.display.flip()

    def draw_game_over(self, score):
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.surface.blit(overlay, (0, 0))

        game_over_text = self.big_font.render("GAME OVER", True, TEXT_COLOR)
        score_text = self.font.render(f"Score: {score}  —  Press any key", True, TEXT_COLOR)

        self.surface.blit(
            game_over_text,
            game_over_text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 30)),
        )
        self.surface.blit(
            score_text,
            score_text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 30)),
        )
        pygame.display.flip()

    def tick(self, fps):
        self.clock.tick(fps)

    def cleanup(self):
        pygame.quit()

    # ---- private helpers ----

    def _draw_snake(self, snake):
        for i, (col, row) in enumerate(snake.segments):
            color = SNAKE_HEAD_COLOR if i == 0 else SNAKE_COLOR
            rect = pygame.Rect(col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(self.surface, color, rect)
            pygame.draw.rect(self.surface, BG_COLOR, rect, 1)  # thin border

    def _draw_food(self, food):
        col, row = food.position
        rect = pygame.Rect(col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
        pygame.draw.rect(self.surface, FOOD_COLOR, rect)

    def _draw_score(self, score):
        text = self.font.render(f"Score: {score}", True, TEXT_COLOR)
        self.surface.blit(text, (8, 4))
