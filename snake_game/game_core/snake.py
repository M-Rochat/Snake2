from .config import GRID_WIDTH, GRID_HEIGHT, INITIAL_LENGTH


class Snake:
    def __init__(self):
        mid_col = GRID_WIDTH // 2
        mid_row = GRID_HEIGHT // 2
        self.segments = [(mid_col - i, mid_row) for i in range(INITIAL_LENGTH)]
        self.direction = (1, 0)  # moving right

    @property
    def head(self):
        return self.segments[0]

    def set_direction(self, dx, dy):
        # Prevent 180-degree reversal
        if (dx, dy) == (-self.direction[0], -self.direction[1]):
            return
        self.direction = (dx, dy)

    def move(self):
        hx, hy = self.head
        dx, dy = self.direction
        new_head = (hx + dx, hy + dy)
        self.segments.insert(0, new_head)
        return self.segments.pop()

    def grow(self, tail):
        self.segments.append(tail)

    def has_self_collision(self):
        return self.head in self.segments[1:]

    def has_wall_collision(self):
        hx, hy = self.head
        return hx < 0 or hx >= GRID_WIDTH or hy < 0 or hy >= GRID_HEIGHT
