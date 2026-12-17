
from data import generate_data
from genetic_algorithm import run_ga
from constraints import (
    calculate_weight,
    calculate_value,
    count_conflicts,
    is_valid
)


items, conflicts, capacity = generate_data()

result = run_ga(
    items,
    conflicts,
    capacity,
    seed=42,
    constraint_method="repair",
    crossover_method="one_point"
)

solution = result["best_valid_solution"]

print("Лучшее допустимое решение:")

if solution is None:
    print("Допустимое решение не найдено")
else:
    selected_items = [
        i for i, value in enumerate(solution)
        if value == 1
    ]

    print("Выбранные предметы:", selected_items)
    print("Общий вес:", calculate_weight(solution, items))
    print("Общая ценность:", calculate_value(solution, items))
    print("Количество конфликтов:", count_conflicts(solution, conflicts))
    print("Допустимость:", is_valid(solution, items, conflicts, capacity))

print()
print("Лучшая ценность по поколениям:", result["history"][-1])
