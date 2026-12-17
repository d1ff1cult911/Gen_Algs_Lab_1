
def calculate_weight(solution, items):
    return sum(
        solution[i] * items[i]["weight"]
        for i in range(len(items))
    )


def calculate_value(solution, items):
    return sum(
        solution[i] * items[i]["value"]
        for i in range(len(items))
    )


def count_conflicts(solution, conflicts):
    return sum(
        1 for i, j in conflicts
        if solution[i] == 1 and solution[j] == 1
    )


def is_valid(solution, items, conflicts, capacity):
    total_weight = calculate_weight(solution, items)
    conflict_count = count_conflicts(solution, conflicts)

    return total_weight <= capacity and conflict_count == 0


def evaluate_with_penalty(solution, items, conflicts, capacity):
    total_weight = calculate_weight(solution, items)
    total_value = calculate_value(solution, items)
    conflict_count = count_conflicts(solution, conflicts)

    overweight = max(0, total_weight - capacity)

    weight_penalty = 10
    conflict_penalty = 200

    fitness = (
        total_value
        - overweight * weight_penalty
        - conflict_count * conflict_penalty
    )

    return fitness


def repair_solution(solution, items, conflicts, capacity):
    repaired = solution[:]

    while True:
        conflicting_pairs = [
            (i, j)
            for i, j in conflicts
            if repaired[i] == 1 and repaired[j] == 1
        ]

        if not conflicting_pairs:
            break

        for i, j in conflicting_pairs:
            if repaired[i] == 0 or repaired[j] == 0:
                continue

            ratio_i = items[i]["value"] / items[i]["weight"]
            ratio_j = items[j]["value"] / items[j]["weight"]

            if ratio_i < ratio_j:
                repaired[i] = 0
            else:
                repaired[j] = 0

    while calculate_weight(repaired, items) > capacity:
        selected = [
            i for i in range(len(repaired))
            if repaired[i] == 1
        ]

        worst_item = min(
            selected,
            key=lambda i: items[i]["value"] / items[i]["weight"]
        )

        repaired[worst_item] = 0

    return repaired
