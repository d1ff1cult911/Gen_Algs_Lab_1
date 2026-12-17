
from data import generate_data
from constraints import (
    calculate_weight,
    calculate_value,
    count_conflicts,
    is_valid,
    repair_solution
)
from heuristics import greedy_search


items, conflicts, capacity = generate_data()

valid_greedy = greedy_search(items, conflicts, capacity)

valid_repaired = repair_solution(
    [1] * len(items),
    items,
    conflicts,
    capacity
)

invalid_weight = [1] * len(items)

conflict_pair = conflicts[0]
invalid_conflict = [0] * len(items)
invalid_conflict[conflict_pair[0]] = 1
invalid_conflict[conflict_pair[1]] = 1

solutions = [
    ("Допустимое решение 1: жадный алгоритм", valid_greedy),
    ("Допустимое решение 2: после ремонта", valid_repaired),
    ("Недопустимое решение 1: превышение вместимости", invalid_weight),
    ("Недопустимое решение 2: конфликт предметов", invalid_conflict)
]

print("Вместимость рюкзака:", capacity)

for name, solution in solutions:
    weight = calculate_weight(solution, items)
    value = calculate_value(solution, items)
    conflict_count = count_conflicts(solution, conflicts)
    valid = is_valid(solution, items, conflicts, capacity)

    selected_items = [
        i for i, bit in enumerate(solution)
        if bit == 1
    ]

    print()
    print(name)
    print("Выбранные предметы:", selected_items)
    print("Общий вес:", weight)
    print("Общая ценность:", value)
    print("Количество конфликтов:", conflict_count)
    print("Допустимость:", valid)
