import numpy as np
from math import ceil


def ensure_fillnet(env):
    """No-op: correctness requires a live, seed- and liquid-state-dependent
    walk, so no global cache can validly replace it. Kept for API parity."""
    pass


def _flood_fill_down(env, x0, y0, max_count):
    """Iterative, pyodide-safe port of FloodFillDown. Preserves the original's
    exact DFS push order (+x, -x, -y) so early termination (counter > max_count
    stops further branching) truncates to the same cell set as the recursive
    C# version, not just an equivalent-size different set."""
    W, H = env.width, env.height
    visited = np.zeros((W, H), dtype=bool)
    blocks = env.worldBlocks
    fluid = env.fluid

    stack = [(x0, y0)]
    fill_list = []
    count = 0

    while stack:
        x, y = stack.pop()

        if x < 1 or x >= W or y < 1 or y >= H:
            continue
        if visited[x, y] or blocks[x, y] != 0 or fluid[x, y] != 0:
            continue

        count += 1
        if count > max_count:
            continue  # matches original: cell not visited/added, no further branching

        visited[x, y] = True
        fill_list.append((x, y))

        # push in reverse so pop order matches recursive call order: +x, -x, y-1
        stack.append((x, y - 1))
        stack.append((x - 1, y))
        stack.append((x + 1, y))

    return count, fill_list


def cached_fill(env, x, y, fill, max_fill):
    if not isinstance(fill, (int, np.integer)) or not 43 <= fill <= 65535:
        raise ValueError("liquid tile IDs must be integer values from 43 to 65535")
    if not 0 <= x < env.width or not 0 <= y < env.height:
        return False

    count, fill_list = _flood_fill_down(env, x, y, max_fill)

    if count <= max_fill:
        for fx, fy in fill_list:
            env.fluid[fx, fy] = fill
        return True
    return False


def place_liquids(env, per_chunk, liquid_type, max_fill):
    if not isinstance(liquid_type, (int, np.integer)) or not 43 <= liquid_type <= 65535:
        raise ValueError("liquid tile IDs must be integer values from 43 to 65535")
    half_w, half_h = env.width // 2, env.height // 2
    rand = env.Random
    amount = env.chunkWidth * env.chunkHeight * per_chunk

    for _ in range(ceil(amount)):
        x = int(rand.Range(-half_w, half_w)) + half_w
        y = int(rand.Range(-half_h, half_h - 32)) + half_h
        cached_fill(env, x, y, liquid_type, max_fill)


def start_fill(env, block_pos, fill, max_fill):
    return cached_fill(env, int(block_pos.x), int(block_pos.y), fill, max_fill)
