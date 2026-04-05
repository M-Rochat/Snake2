import sys
from enum import Enum, auto

from .snake import Snake
from .food import Food
from .renderer import Renderer
from .input_handler import InputHandler, Action, DIRECTION_VECTORS
from .config import FPS


class _State(Enum):
    PLAYING = auto()
    GAME_OVER = auto()


class Game:
    def __init__(self):
        self.renderer = Renderer()
        self.input_handler = InputHandler()
        self._reset()

    def run(self):
        try:
            while True:
                if self.state == _State.PLAYING:
                    self._playing_step()
                else:
                    self._game_over_step()
        finally:
            self.renderer.cleanup()

    # ---- internal ----

    def _reset(self):
        self.snake = Snake()
        self.food = Food(occupied=set(self.snake.segments))
        self.score = 0
        self.state = _State.PLAYING

    def _playing_step(self):
        actions = self.input_handler.process_events(game_over=False)

        for action in actions:
            if action == Action.QUIT:
                self.renderer.cleanup()
                sys.exit()
            vec = DIRECTION_VECTORS.get(action)
            if vec:
                self.snake.set_direction(*vec)

        tail = self.snake.move()

        if self.snake.has_wall_collision() or self.snake.has_self_collision():
            self.state = _State.GAME_OVER
            self.renderer.draw_frame(self.snake, self.food, self.score)
            self.renderer.draw_game_over(self.score)
            return

        if self.snake.head == self.food.position:
            self.snake.grow(tail)
            self.food.respawn(occupied=set(self.snake.segments))
            self.score += 1

        self.renderer.draw_frame(self.snake, self.food, self.score)
        self.renderer.tick(FPS)

    def _game_over_step(self):
        actions = self.input_handler.process_events(game_over=True)
        for action in actions:
            if action == Action.QUIT:
                self.renderer.cleanup()
                sys.exit()
            if action == Action.RESTART:
                self._reset()
                return
        self.renderer.tick(FPS)
