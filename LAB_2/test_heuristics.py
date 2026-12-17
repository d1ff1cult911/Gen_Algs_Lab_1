
from data import generate_data
from heuristics import greedy_search, random_search
from constraints import (
    calculate_weight,
    calculate_value,
    count_conflicts,
    is_valid
)


items, conflicts, capacity = generate_data()

greedy_solution = greedy_search(
    items, conflicts, capacity
)

random_result = random_search(
    items,
    conflicts,
    capacity,
    iterations=30000,
    seed=42
)

solutions = [
    ("Жадный алгоритм", greedy_solution),
    ("Случайный поиск", random_result["best_solution"])
]

for name, solution in solutions:
    print()
    print(name)
    print("Выбранные предметы:", [
        i for i, value in enumerate(solution) if value == 1
    ])
    print("Вес:", calculate_weight(solution, items))
    print("Ценность:", calculate_value(solution, items))
    print("Конфликты:", count_conflicts(solution, conflicts))
    print("Допустимость:", is_valid(
        solution, items, conflicts, capacity
    ))
