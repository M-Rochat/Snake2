# Snake Game with Pygame

## Prerequisites

- Python 3.x installed
- Install pygame: `pip install pygame`

## Project Structure

```
snake_game/
├── main.py              # Entry point — parses args, launches the game
├── config.py            # All constants and configuration
├── game.py              # Game class — owns the loop and orchestrates everything
├── snake.py             # Snake class — movement, growth, collision with self
├── food.py              # Food class — spawning, drawing
├── renderer.py          # Renderer class — all drawing/display logic
├── input_handler.py     # InputHandler — translates pygame events to actions
└── requirements.txt     # pygame dependency
```

---

## Module Responsibilities

### `config.py` — Constants & Configuration

All tunable values live here so nothing is hard-coded elsewhere.

- Screen dimensions: `SCREEN_WIDTH = 600`, `SCREEN_HEIGHT = 400`
- Grid cell size: `CELL_SIZE = 20`
- Derived grid dimensions: `GRID_WIDTH = SCREEN_WIDTH // CELL_SIZE`, `GRID_HEIGHT = SCREEN_HEIGHT // CELL_SIZE`
- Colors: `BG_COLOR`, `SNAKE_COLOR`, `SNAKE_HEAD_COLOR`, `FOOD_COLOR`, `TEXT_COLOR`
- Initial FPS: `FPS = 10`
- Initial snake length: `INITIAL_LENGTH = 3`
- Window title: `TITLE = "Snake"`

### `snake.py` — Snake Class

Manages the snake's body and movement logic. Works in **grid coordinates** (not pixels).

- **Attributes**: `segments` (list of `(col, row)` tuples), `direction` (current `(dx, dy)`)
- **`__init__(self)`**: create the initial snake at the center of the grid
- **`set_direction(self, dx, dy)`**: update direction, rejecting 180° reversals
- **`move(self)`**: compute new head from current head + direction, insert it at front, return the popped tail segment
- **`grow(self, tail)`**: re-append the previously popped tail so the snake gets longer
- **`head` property**: return `segments[0]`
- **`has_self_collision(self) -> bool`**: check if head overlaps any other segment
- **`has_wall_collision(self) -> bool`**: check if head is outside grid bounds

### `food.py` — Food Class

Handles food placement. Works in grid coordinates.

- **Attributes**: `position` — a single `(col, row)` tuple
- **`__init__(self, occupied)`**: place food at a random cell not in `occupied`
- **`respawn(self, occupied)`**: pick a new valid position
- **`_random_free_cell(self, occupied) -> (col, row)`**: helper that generates random grid positions until one is free

### `input_handler.py` — InputHandler

Translates raw pygame events into game-level actions.

- **`process_events(self) -> list[Action]`**: iterate `pygame.event.get()`, return a list of action enums/strings:
  - `QUIT` — window close or Escape
  - `DIRECTION_UP / DOWN / LEFT / RIGHT` — arrow keys or WASD
  - `RESTART` — any key press on the game-over screen

This keeps all SDL/pygame event knowledge out of the game logic.

### `renderer.py` — Renderer Class

All pygame drawing is isolated here.

- **`__init__(self)`**: call `pygame.init()`, create the display surface, load font, create clock
- **`draw_frame(self, snake, food, score)`**:
  1. Fill background
  2. Draw each snake segment as a rect (highlight the head with a different color)
  3. Draw food rect
  4. Render score text in the top-left corner
  5. `pygame.display.flip()`
- **`draw_game_over(self, score)`**: overlay "GAME OVER" and score centered on screen
- **`tick(self, fps)`**: call `self.clock.tick(fps)`
- **`cleanup(self)`**: call `pygame.quit()`

Grid-to-pixel conversion (`col * CELL_SIZE`, `row * CELL_SIZE`) happens only inside this module.

### `game.py` — Game Class

Orchestrates the game loop; depends on all other modules.

- **`__init__(self)`**: instantiate `Renderer`, `InputHandler`, call `_reset()`
- **`_reset(self)`**: create fresh `Snake` and `Food`, set `score = 0`, `state = PLAYING`
- **`run(self)`**: the outer loop — keeps running until the user quits
  - Delegates to `_playing_step()` or `_game_over_step()` based on `self.state`
- **`_playing_step(self)`**:
  1. Get actions from `InputHandler`
  2. Update snake direction
  3. Move snake
  4. Check wall/self collision → switch to `GAME_OVER` state
  5. Check food collision → grow snake, respawn food, increment score
  6. Call renderer to draw the frame
  7. Tick the clock
- **`_game_over_step(self)`**:
  1. Draw game-over screen
  2. Wait for `RESTART` or `QUIT` action
  3. On restart → call `_reset()` and switch back to `PLAYING`

### `main.py` — Entry Point

```python
from game import Game

if __name__ == "__main__":
    game = Game()
    game.run()
```

---

## Implementation Steps

### Step 1 — `config.py`

Define all constants listed above.

### Step 2 — `snake.py`

Implement the `Snake` class. Unit-testable with no pygame dependency — it only works with grid tuples.

### Step 3 — `food.py`

Implement the `Food` class. Also pure logic, no pygame.

### Step 4 — `input_handler.py`

Implement `InputHandler`. This is the thinnest pygame-dependent layer.

### Step 5 — `renderer.py`

Implement `Renderer`. All `pygame.draw` and `pygame.font` calls go here.

### Step 6 — `game.py`

Wire everything together in the `Game` class. Implement the main loop with `PLAYING` / `GAME_OVER` states.

### Step 7 — `main.py`

Create the entry point. Optionally accept CLI args (e.g., `--width`, `--speed`).

### Step 8 — Test & Iterate

- Run with `python main.py`
- Verify movement, growth, collisions, score, and restart
- Tweak `FPS`, colors, and grid size in `config.py`

---

## Optional Enhancements

- **Speed scaling**: increase FPS as the score grows (modify `tick` call in `game.py`)
- **Grid lines**: add a `draw_grid()` method to `Renderer`
- **High score**: add a `ScoreManager` class that reads/writes a file
- **Sound effects**: add a `SoundManager` class using `pygame.mixer`
- **Wrap-around mode**: add a flag in `config.py`; adjust `Snake.move()` to wrap instead of collide

## Run

```bash
cd snake_game
pip install -r requirements.txt
python main.py
```
