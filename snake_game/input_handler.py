from enum import Enum, auto
import pygame


class Action(Enum):
    QUIT = auto()
    DIRECTION_UP = auto()
    DIRECTION_DOWN = auto()
    DIRECTION_LEFT = auto()
    DIRECTION_RIGHT = auto()
    RESTART = auto()


# Map keys to actions
_KEY_MAP = {
    pygame.K_UP: Action.DIRECTION_UP,
    pygame.K_w: Action.DIRECTION_UP,
    pygame.K_DOWN: Action.DIRECTION_DOWN,
    pygame.K_s: Action.DIRECTION_DOWN,
    pygame.K_LEFT: Action.DIRECTION_LEFT,
    pygame.K_a: Action.DIRECTION_LEFT,
    pygame.K_RIGHT: Action.DIRECTION_RIGHT,
    pygame.K_d: Action.DIRECTION_RIGHT,
    pygame.K_ESCAPE: Action.QUIT,
}

# Map direction actions to (dx, dy)
DIRECTION_VECTORS = {
    Action.DIRECTION_UP: (0, -1),
    Action.DIRECTION_DOWN: (0, 1),
    Action.DIRECTION_LEFT: (-1, 0),
    Action.DIRECTION_RIGHT: (1, 0),
}


class InputHandler:
    def process_events(self, game_over=False):
        actions = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                actions.append(Action.QUIT)
            elif event.type == pygame.KEYDOWN:
                if game_over:
                    if event.key == pygame.K_ESCAPE:
                        actions.append(Action.QUIT)
                    else:
                        actions.append(Action.RESTART)
                else:
                    action = _KEY_MAP.get(event.key)
                    if action is not None:
                        actions.append(action)
        return actions
