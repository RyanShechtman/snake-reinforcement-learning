import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
from numba import njit


@njit(cache=True)
def analyze_move(snake, position, food, n, analyze_gaps):
    """Original reachability plus optional post-move gap information."""
    eating = position[0] == food[0] and position[1] == food[1]
    blocked = np.zeros((n, n), dtype=np.bool_)
    length = len(snake) if eating else len(snake) - 1
    for i in range(length):
        r, c = snake[i]
        blocked[r, c] = True
    tr, tc = snake[-1] if eating else snake[-2]
    r, c = position
    if r < 0 or c < 0 or r >= n or c >= n or blocked[r, c]:
        return 0.0, 0, 0, 0, 0.0

    visited = np.zeros((n, n), dtype=np.bool_)
    stack = np.empty((n*n, 2), dtype=np.int64)
    stack[0, 0], stack[0, 1] = r, c
    visited[r, c] = True
    top = 1
    count = 0
    tail_reachable = 0
    food_reachable = 0
    while top > 0:
        top -= 1
        r, c = stack[top]
        count += 1
        if abs(r-tr) + abs(c-tc) == 1:
            tail_reachable = 1
        if r == food[0] and c == food[1]:
            food_reachable = 1
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            nr, nc = r+dr, c+dc
            if 0 <= nr < n and 0 <= nc < n and not blocked[nr,nc] and not visited[nr,nc]:
                visited[nr,nc] = True
                stack[top,0], stack[top,1] = nr,nc
                top += 1

    gap = 0.0
    if analyze_gaps:
        # After the move, the new head occupies its cell. The tail has
        # already been excluded above unless food is collected.
        blocked[position[0], position[1]] = True
        visited[:] = False
        components = 0
        free_count = n*n - len(snake) - int(eating)
        # Two isolated empty cells => gap score 1, connected space => 0.
        if free_count > 1:
            for r in range(n):
                for c in range(n):
                    if blocked[r,c] or visited[r,c]:
                        continue
                    components += 1
                    visited[r,c] = True
                    stack[0,0], stack[0,1] = r,c
                    top = 1
                    while top > 0:
                        top -= 1
                        rr, cc = stack[top]
                        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                            nr, nc = rr+dr, cc+dc
                            if 0 <= nr < n and 0 <= nc < n and not blocked[nr,nc] and not visited[nr,nc]:
                                visited[nr,nc] = True
                                stack[top,0], stack[top,1] = nr,nc
                                top += 1
            gap = (components - 1) / (free_count - 1)
    return count / (n*n), tail_reachable, int(eating), food_reachable, gap


@njit(cache=True)
def empty_components(snake, n):
    """Count 4-connected components of cells not occupied by the snake.

    The food cell is empty for connectivity purposes. An entirely full board
    has zero components. This is a static measure, not a proof of solvability.
    """
    seen = np.zeros((n, n), dtype=np.bool_)
    for r, c in snake:
        seen[r, c] = True
    stack = np.empty((n*n, 2), dtype=np.int64)
    components = 0
    for r in range(n):
        for c in range(n):
            if seen[r, c]:
                continue
            components += 1
            seen[r, c] = True
            stack[0, 0], stack[0, 1] = r, c
            top = 1
            while top:
                top -= 1
                rr, cc = stack[top]
                for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < n and 0 <= nc < n and not seen[nr, nc]:
                        seen[nr, nc] = True
                        stack[top, 0], stack[top, 1] = nr, nc
                        top += 1
    return components


class SnakeEnv(gym.Env):

    def __init__(self, grid_size=11, timeout=None, observation_mode="gap27", movement_penalty=0.0,
                 gap_penalty=0.0, gap_start_score=200, trap_penalty=1.0,
                 trap_disable_score=None, win_reward=300.0):
        if grid_size < 8:
            raise ValueError("Grid size must be at least 8")

        super().__init__()

        self.grid_size = grid_size
        self.timeout = grid_size**2 if timeout is None else timeout
        if self.timeout < 1:
            raise ValueError("Timeout must be positive")
        if movement_penalty < 0:
            raise ValueError("Specify movement penalty as a nonnegative magnitude")
        if not np.isfinite(gap_penalty) or gap_penalty < 0:
            raise ValueError("Gap penalty must be a finite nonnegative magnitude")
        if not isinstance(gap_start_score, (int, np.integer)) or gap_start_score < 0:
            raise ValueError("Gap start score must be a nonnegative integer")
        if not np.isfinite(trap_penalty) or trap_penalty < 0:
            raise ValueError("Trap penalty must be finite and nonnegative")
        if trap_disable_score is not None and (not isinstance(trap_disable_score, (int, np.integer)) or not 0 <= trap_disable_score <= grid_size**2 - 3):
            raise ValueError("Invalid trap-disable score")
        if not np.isfinite(win_reward) or win_reward <= 0:
            raise ValueError("Win reward must be finite and positive")
        self.trap_penalty = float(trap_penalty)
        self.trap_disable_score = trap_disable_score
        self.win_reward = float(win_reward)
        self.gap_penalty = float(gap_penalty)
        self.gap_start_score = int(gap_start_score)
        self.movement_penalty = float(movement_penalty)
        self.observation_mode = observation_mode
        sizes = {"legacy17": 17, "food21": 21, "time22": 22, "gap27": 27, "full_board": 17 + 2*grid_size**2}
        if observation_mode not in sizes:
            raise ValueError(f"Unknown observation mode: {observation_mode}")
        self.action_space = spaces.Discrete(3)

        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(sizes[observation_mode],),
            dtype=np.float32
        )

    def _spawn_food(self):
        occupied = set(self.snake)
        valid_cells = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size) if (x, y) not in occupied]
        if valid_cells:
            return valid_cells[self.np_random.integers(len(valid_cells))]
        return None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        center = self.grid_size // 2
        self.snake = [(center, center-2), (center, center-3), (center, center-4)]
        self.direction = (0, 1)
        self.food = self._spawn_food()
        self.score = 0
        self.steps_without_food = 0

        if options is not None and options.get("start_state") is not None:
            self._restore_start(options["start_state"])

        observation = self._get_obs()
        return observation, {"score": self.score}

    def _restore_start(self, start):
        """Restore a validated nonterminal board for training only."""
        snake = [tuple(p) for p in start["snake"]]
        food = tuple(start["food"])
        direction = tuple(start["direction"])
        n = self.grid_size
        def inside(p):
            return len(p) == 2 and all(isinstance(v, (int, np.integer)) and 0 <= v < n for v in p)
        if not 3 <= len(snake) < n*n or any(not inside(p) for p in snake):
            raise ValueError("Invalid curriculum snake length or coordinates")
        if len(set(snake)) != len(snake) or not inside(food) or food in snake:
            raise ValueError("Overlapping snake or invalid food")
        if any(abs(a[0]-b[0]) + abs(a[1]-b[1]) != 1 for a,b in zip(snake, snake[1:])):
            raise ValueError("Snake must be a contiguous path")
        expected = (snake[0][0]-snake[1][0], snake[0][1]-snake[1][1])
        if direction != expected:
            raise ValueError("Direction must agree with head and neck")
        self.snake = snake
        self.food = food
        self.direction = direction
        self.score = len(snake)-3
        # Deliberately give curriculum starts a fresh no-food budget.
        self.steps_without_food = 0

    def step(self, action):
        trap_active = self.trap_disable_score is None or self.score < self.trap_disable_score
        self.steps_without_food += 1
        # A move can increase score by at most one. Compute the before state
        # only when the optional penalty could become active on this move.
        check_gaps = (self.gap_penalty > 0 and
                      self.score + 1 >= self.gap_start_score)
        before_components = (empty_components(np.asarray(self.snake, dtype=np.int64), self.grid_size)
                             if check_gaps else 0)
        new_gaps = 0
        gap_cost = 0.0
        # UP    = (-1, 0)
        # DOWN  = (1, 0)
        # LEFT  = (0, -1)
        # RIGHT = (0, 1)
        chosen_space = self.reachable_spaces[action]
        best_space = max(self.reachable_spaces)
        (row, col) = self.direction
        if action == 1:
            self.direction = (-col, row)
        if action == 2:
            self.direction = (col, -row)

        new_head = (self.snake[0][0] + self.direction[0], self.snake[0][1] + self.direction[1])

        terminated = False
        reward = 0


        # Handle collision if snake hits itself or hits the edge

        if new_head[0] < 0 or new_head[1] < 0 or new_head[0] >= self.grid_size or new_head[1] >= self.grid_size or new_head in self.snake[:-1]:
            terminated = True
            reward = -10
        else:
            self.snake.insert(0, new_head)

            # Snake collects food
            if new_head == self.food:
                self.score += 1
                reward = 10
                self.food = self._spawn_food()
                self.steps_without_food = 0

                if self.food is None:
                    # The game is won
                    terminated = True
                    reward = self.win_reward
            else:
                self.snake.pop()
                reward -= self.movement_penalty

        # Penalize potentially trapping movements
        trap_cost = 0.0
        if not terminated and trap_active and chosen_space < 0.5 * best_space:
            trap_cost = self.trap_penalty
            reward -= trap_cost

        # Charge only for increases in fragmentation, not for existing gaps.
        # Compare the actual post-move board including the new head and the
        # vacated tail (unless growing). Do not alter collisions or victories.
        if check_gaps and not terminated and self.score >= self.gap_start_score:
            after_components = empty_components(np.asarray(self.snake, dtype=np.int64), self.grid_size)
            new_gaps = max(0, after_components - before_components)
            gap_cost = self.gap_penalty * new_gaps
            reward -= gap_cost

        observation = self._get_obs()
        truncated = self.steps_without_food >= self.timeout and not terminated
        info = {"score": self.score, "new_gap_regions": new_gaps, "gap_cost": gap_cost, "trap_cost": trap_cost}

        return observation, reward, terminated, truncated, info

    def _get_obs(self):
        row, col = self.snake[0]
        dr, dc = self.direction
        positions = [(row+dr, col+dc), (row-dc, col+dr), (row+dc, col-dr)]
        occupied = set(self.snake[:-1])
        danger = [int(r < 0 or c < 0 or r >= self.grid_size or c >= self.grid_size or (r,c) in occupied) for r,c in positions]
        directions = [int(self.direction == d) for d in [(-1,0),(1,0),(0,-1),(0,1)]]
        food = [int(self.food[0] < row), int(self.food[0] > row), int(self.food[1] < col), int(self.food[1] > col)] if self.food is not None else [0,0,0,0]
        snake = np.asarray(self.snake, dtype=np.int64)
        food_position = self.food if self.food is not None else (-1,-1)
        results = [analyze_move(snake, p, food_position, self.grid_size, self.observation_mode == "gap27") for p in positions]
        space = [r[0] for r in results]
        tail = [r[1] for r in results]
        self.reachable_spaces = space
        features = danger + directions + food + space + tail

        if self.observation_mode in ("food21", "time22"):
            # Append only: preserve the exact original 17-feature prefix.
            features += [len(self.snake) / self.grid_size**2]
            features += [int(self.food is not None and p == self.food and not d)
                         for p, d in zip(positions, danger)]
            if self.observation_mode == "time22":
                features += [min(1.0, self.steps_without_food / self.timeout)]

        if self.observation_mode == "gap27":
            features += [r[2] for r in results]  # immediate food
            features += [r[3] for r in results]  # reachable current food
            features += [r[4] for r in results]  # post-move fragmentation
            features += [len(self.snake) / self.grid_size**2]
        features = np.asarray(features, dtype=np.float32)
        if self.observation_mode != "full_board":
            return features

        body_board = np.zeros((self.grid_size,self.grid_size), dtype=np.float32)
        for i, (r,c) in enumerate(self.snake):
            body_board[r,c] = (len(self.snake)-i)/len(self.snake)
        food_board = np.zeros_like(body_board)
        if self.food is not None:
            food_board[self.food] = 1.0
        return np.concatenate((features, body_board.ravel(), food_board.ravel()))

    def render(self):
        cell_size = 40
        window_size = self.grid_size * cell_size

        if not hasattr(self, "screen"):
            pygame.init()
            self.screen = pygame.display.set_mode((window_size, window_size))
            pygame.display.set_caption("Snake RL")

        self.screen.fill((20, 20, 20))

        for i, (row, col) in enumerate(self.snake):
            color = (0, 130, 0) if i == 0 else (0, 200, 0)

            pygame.draw.rect(self.screen, color,
                            (col * cell_size, row * cell_size,
                            cell_size - 1, cell_size - 1))

        if self.food is not None:
            row, col = self.food
            pygame.draw.rect(self.screen, (255, 0, 0),
                            (col * cell_size, row * cell_size,
                            cell_size - 1, cell_size - 1))

        pygame.event.pump()
        pygame.display.flip()

    def close(self):
        if hasattr(self, "screen"):
            pygame.quit()
            del self.screen


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    for mode, size in [("legacy17",17),("food21",21),("time22",22),("gap27",27),("full_board",467)]:
        env = SnakeEnv(grid_size=15, observation_mode=mode)
        check_env(env, skip_render_check=True)
        obs, _ = env.reset(seed=42)
        assert obs.shape == (size,) and env.observation_space.contains(obs)
        env.close()
    env = SnakeEnv()
    env.reset(seed=42)
    env.food = (5,4)
    obs = env._get_obs()
    assert obs[17] == 1 and obs[20] == 1
    obs, reward, terminated, truncated, info = env.step(0)
    assert reward == 10 and info["score"] == 1 and len(env.snake) == 4
    env.reset(seed=42)
    env.snake = [(5,10),(5,9),(5,8)]
    env.food = (0,0)
    env._get_obs()
    obs, reward, terminated, truncated, info = env.step(0)
    assert terminated and reward == -10
    for penalty in [0.0,0.05]:
        env = SnakeEnv(movement_penalty=penalty)
        env.reset(seed=42)
        env.food = (0,0)
        env._get_obs()
        obs, reward, terminated, truncated, info = env.step(0)
        assert np.isclose(reward, -penalty) and not terminated and not truncated
        env.close()
    # A vertical snake nearly divides an 8x8 board. Eating the apple at
    # the bottom completes the barrier, splitting the empty area in two.
    # Starting score 4, resulting score 5: test the threshold crossing.
    barrier = {"snake": [(r,3) for r in range(6,-1,-1)],
               "food": (7,3), "direction": (1,0)}
    for cost, threshold, expected_cost in [(0.0,5,0.0),(1.0,5,1.0),(1.0,6,0.0)]:
        env = SnakeEnv(grid_size=8, observation_mode="legacy17",
                       gap_penalty=cost, gap_start_score=threshold)
        env.reset(seed=42, options={"start_state": barrier})
        assert empty_components(np.asarray(env.snake, dtype=np.int64), 8) == 1
        _, reward, terminated, truncated, info = env.step(0)
        assert empty_components(np.asarray(env.snake, dtype=np.int64), 8) == 2
        assert info["score"] == 5 and info["gap_cost"] == expected_cost
        assert reward == 10 - expected_cost and not terminated and not truncated
        env.close()
    print("Environment checks and game mechanics tests passed!")
