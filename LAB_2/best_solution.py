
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

if solution is None:
    print("Допустимое решение не найдено")
else:
    selected_items = [
        i for i, bit in enumerate(solution)
        if bit == 1
    ]

    print("ЛУЧШЕЕ РЕШЕНИЕ ГЕНЕТИЧЕСКОГО АЛГОРИТМА")
    print()

    print("Номер | Вес | Ценность")
    print("-" * 25)

    for i in selected_items:
        print(
            i,
            "|",
            items[i]["weight"],
            "|",
            items[i]["value"]
        )

    print("-" * 25)
    print("Количество выбранных предметов:", len(selected_items))
    print("Общий вес:", calculate_weight(solution, items))
    print("Общая ценность:", calculate_value(solution, items))
    print("Вместимость рюкзака:", capacity)
    print("Количество конфликтов:", count_conflicts(solution, conflicts))
    print("Решение допустимо:", is_valid(
        solution, items, conflicts, capacity
    ))
