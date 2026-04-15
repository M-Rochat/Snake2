"""
A* agent for Snake.

Decision flow each step:
  1. Find A* path to food.
  2. Simulate eating: advance the snake along that path and check whether
     it can still reach its own tail afterward (escape-route check).
     If yes → take the food path.
  3. If no food path or escape check fails → chase the tail via A*
     (keeps the snake circling safely).
  4. Last resort → any non-suicidal move.

Action encoding (matches SnakeEnv):
    0 = UP    (dy = -1)
    1 = DOWN  (dy = +1)
    2 = LEFT  (dx = -1)
    3 = RIGHT (dx = +1)
"""

import heapq
from game_core.config import GRID_WIDTH, GRID_HEIGHT

# Direction vectors indexed by action id
_ACTION_DIR = {
    0: (0, -1),   # UP
    1: (0, 1),    # DOWN
    2: (-1, 0),   # LEFT
    3: (1, 0),    # RIGHT
}

_DIR_ACTION = {v: k for k, v in _ACTION_DIR.items()}


def _heuristic(a, b):
    """Manhattan distance heuristic."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _astar(start, goal, obstacles):
    """
    Return the list of (x, y) positions from start to goal (inclusive),
    or None if no path exists.
    obstacles: set of (x, y) cells that cannot be entered.
    """
    open_heap = []
    heapq.heappush(open_heap, (0 + _heuristic(start, goal), 0, start, None))
    came_from = {}  # node -> parent
    g_score = {start: 0}

    while open_heap:
        _, g, current, parent = heapq.heappop(open_heap)

        if current in came_from:
            continue
        came_from[current] = parent

        if current == goal:
            # Reconstruct path
            path = []
            node = current
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path

        for dx, dy in _ACTION_DIR.values():
            nx, ny = current[0] + dx, current[1] + dy
            neighbour = (nx, ny)
            if nx < 0 or nx >= GRID_WIDTH or ny < 0 or ny >= GRID_HEIGHT:
                continue
            if neighbour in obstacles:
                continue
            new_g = g + 1
            if new_g < g_score.get(neighbour, float("inf")):
                g_score[neighbour] = new_g
                f = new_g + _heuristic(neighbour, goal)
                heapq.heappush(open_heap, (f, new_g, neighbour, current))

    return None


def _can_reach(start, goal, obstacles):
    """Return True if goal is reachable from start given obstacles (BFS)."""
    from collections import deque
    visited = {start}
    queue = deque([start])
    while queue:
        pos = queue.popleft()
        if pos == goal:
            return True
        for dx, dy in _ACTION_DIR.values():
            nx, ny = pos[0] + dx, pos[1] + dy
            nb = (nx, ny)
            if nb in visited or nb in obstacles:
                continue
            if nx < 0 or nx >= GRID_WIDTH or ny < 0 or ny >= GRID_HEIGHT:
                continue
            visited.add(nb)
            queue.append(nb)
    return False


def _longest_path(start, goal, obstacles, max_nodes=3000):
    """
    Approximate the longest simple path from start to goal avoiding obstacles.

    Uses DFS with an anti-heuristic: neighbours are sorted by *decreasing*
    Manhattan distance to the goal so we wind as far as possible before
    arriving.  A node budget caps the search time.

    Returns the best path found (list of cells including start and goal),
    or None if goal is unreachable.
    """
    best = [None]
    budget = [max_nodes]

    def dfs(pos, path, visited):
        if budget[0] <= 0:
            return
        budget[0] -= 1

        if pos == goal:
            if best[0] is None or len(path) > len(best[0]):
                best[0] = list(path)
            return

        # Neighbours sorted farthest-from-goal first
        neighbours = []
        for dx, dy in _ACTION_DIR.values():
            nx, ny = pos[0] + dx, pos[1] + dy
            nb = (nx, ny)
            if nb in visited or nb in obstacles:
                continue
            if nx < 0 or nx >= GRID_WIDTH or ny < 0 or ny >= GRID_HEIGHT:
                continue
            neighbours.append(nb)
        neighbours.sort(key=lambda n: _heuristic(n, goal), reverse=True)

        for nb in neighbours:
            visited.add(nb)
            path.append(nb)
            dfs(nb, path, visited)
            path.pop()
            visited.remove(nb)

    visited = {start} | obstacles
    dfs(start, [start], visited)
    return best[0]



def _simulate_snake(segments, path):
    """
    Return the body_set of obstacles after the snake follows `path` to food.
    `path` includes the current head as path[0] and the food cell as path[-1].
    The snake grows by 1 (tail is kept).
    """
    steps = len(path) - 1          # number of moves taken
    new_segments = list(segments)

    # Advance head along path, drop tail each step except the last (growth)
    for i, cell in enumerate(path[1:], start=1):
        new_segments.insert(0, cell)
        if i < steps:              # normal move: drop tail
            new_segments.pop()
        # on the last step (eating food) tail stays → snake grows by 1

    new_head = new_segments[0]
    new_tail = new_segments[-1]
    new_body = set(new_segments[1:-1])
    return new_head, new_tail, new_body


class AStarAgent:
    """Stateless A* agent — call select_action(env) or plan(env) each step."""

    def plan(self, env):
        """
        Given a live SnakeEnv, return (action, path, mode) where:
          - action: int 0-3
          - path:   list of (x, y) cells the agent plans to traverse (may be empty)
          - mode:   "food" | "survival" | "random"
        """
        snake = env.snake
        food = env.food

        head = snake.head
        segments = snake.segments  # list, head at index 0
        food_pos = food.position

        # Body cells the snake currently occupies (tail will vacate next step)
        body_set = set(segments[1:-1])  # exclude head and tail

        # --- Try A* to food with post-eat safety check ---
        path = _astar(head, food_pos, obstacles=body_set)

        if path and len(path) >= 2:
            # Simulate eating and verify the snake can still reach its tail or it is the last apple
            new_head, new_tail, new_body = _simulate_snake(segments, path)
            if _can_reach(new_head, new_tail, new_body) or len(segments) + 1 == GRID_WIDTH * GRID_HEIGHT:
                next_cell = path[1]
                dx = next_cell[0] - head[0]
                dy = next_cell[1] - head[1]
                return _DIR_ACTION[(dx, dy)], path, "food"

        # --- Fallback: longest path to tail ---
        # Tail will vacate next step, so treat it as passable
        tail = segments[-1]
        survival_obstacles = body_set

        survival_path = _longest_path(head, tail, survival_obstacles)
        if survival_path and len(survival_path) >= 2:
            next_cell = survival_path[1]
            dx = next_cell[0] - head[0]
            dy = next_cell[1] - head[1]
            return _DIR_ACTION[(dx, dy)], survival_path, "longpath"
        
        # shortest path to tail as last-ditch fallback
        survival_path = _astar(head, tail, obstacles=survival_obstacles)
        if survival_path and len(survival_path) >= 2:
            next_cell = survival_path[1]
            dx = next_cell[0] - head[0]
            dy = next_cell[1] - head[1]
            return _DIR_ACTION[(dx, dy)], survival_path, "tail"

        # --- Last resort: pick any valid move ---
        current_dir = snake.direction
        for action, (dx, dy) in _ACTION_DIR.items():
            # Don't reverse
            if (dx, dy) == (-current_dir[0], -current_dir[1]):
                continue
            nx, ny = head[0] + dx, head[1] + dy
            if 0 <= nx < GRID_WIDTH and 0 <= ny < GRID_HEIGHT:
                if (nx, ny) not in body_set:
                    return action, [], "random"

        # No safe move — pick anything
        return 0, [], "random"

    def select_action(self, env):
        action, _, _ = self.plan(env)
        return action
