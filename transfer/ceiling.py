"""Exhaustive check of the strict-tail bound on small odd rectangular grids.

The recursion enumerates moves and random food placements without a parity
shortcut. A state value is the number of winning draws among the k! possible
sequences of free-cell ranks, using optimal play before each new draw.
"""
from functools import cache
from math import factorial


def enumerate_boards(width, height):
    n = width * height
    if width < 3 or height < 3 or n % 2 == 0:
        raise ValueError("Use odd dimensions of at least three")
    neighbors = [tuple(q for q in range(n) if
                       abs(p % width - q % width) + abs(p // width - q // width) == 1)
                 for p in range(n)]
    board = frozenset(range(n))

    @cache
    def draw(body):
        if len(body) == n:
            return 1
        return sum(move(body, food, n) for food in board.difference(body))

    @cache
    def move(body, food, remaining):
        best = 0
        for q in neighbors[body[-1]]:
            if q in body:
                continue
            if q == food:
                best = max(best, draw(body + (q,)))
            elif remaining > 1:
                best = max(best, move(body[1:] + (q,), food, remaining - 1))
        return best

    def paths(body):
        if len(body) == n - 3:
            yield body
        else:
            for q in neighbors[body[-1]]:
                if q not in body:
                    yield from paths(body + (q,))

    counts = [0] * (factorial(3) + 1)
    for start in range(n):
        for body in paths((start,)):
            counts[draw(body)] += 1
    draw.cache_clear()
    move.cache_clear()
    return counts


if __name__ == "__main__":
    for dims in ((3, 3), (5, 3)):
        counts = enumerate_boards(*dims)
        print(dims, sum(counts), "ordered bodies, histogram by wins out of six", counts)
        if any(counts[3:]):
            raise AssertionError("Found a counterexample")
