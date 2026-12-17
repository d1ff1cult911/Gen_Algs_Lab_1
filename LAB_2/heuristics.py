
import random

from constraints import (
    calculate_value,
    calculate_weight,
    is_valid,
    repair_solution
)


def greedy_search(items, conflicts, capacity):
    solution = [0] * len(items)

    conflict_map = {i: set() for i in range(len(items))}

    for i, j in conflicts:
        conflict_map[i].add(j)
        conflict_map[j].add(i)

    sorted_items = sorted(
        range(len(items)),
        key=lambda i: items[i]["value"] / items[i]["weight"],
        reverse=True
    )

    current_weight = 0

    for i in sorted_items:
        item_weight = items[i]["weight"]

        if current_weight + item_weight > capacity:
            continue

        has_conflict = any(
            solution[j] == 1
            for j in conflict_map[i]
        )

        if not has_conflict:
            solution[i] = 1
            current_weight += item_weight

    return solution


def random_search(items, conflicts, capacity, iterations=30000, seed=42):
    rng = random.Random(seed)

    best_solution = None
    best_value = float("-inf")

    for _ in range(iterations):
        solution = [
            rng.randint(0, 1)
            for _ in range(len(items))
        ]

        solution = repair_solution(
            solution, items, conflicts, capacity
        )

        value = calculate_value(solution, items)

        if is_valid(solution, items, conflicts, capacity):
            if value > best_value:
                best_value = value
                best_solution = solution[:]

    return {
        "best_solution": best_solution,
        "best_value": best_value
    }
