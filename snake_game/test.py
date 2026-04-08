import snake_env
import numpy as np
# Set numpy print options to show the full array
np.set_printoptions(threshold=np.inf, linewidth=200, suppress=True)

env = snake_env.SnakeEnv()
obs = env.reset()[0]
print(obs)