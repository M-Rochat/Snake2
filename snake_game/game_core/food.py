import random
from .config import GRID_WIDTH, GRID_HEIGHT


class Food:
    def __init__(self, occupied):
        self.position = self._random_free_cell(occupied)

    def respawn(self, occupied):
        self.position = self._random_free_cell(occupied)

    def _random_free_cell(self, occupied):
        while True:
            cell = (random.randint(0, GRID_WIDTH - 1), random.randint(0, GRID_HEIGHT - 1))
            if cell not in occupied:
                return cell
