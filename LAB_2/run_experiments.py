
import csv
import statistics

from config import (
    NUM_RUNS,
    POPULATION_SIZE,
    GENERATIONS
)

from data import generate_data
from genetic_algorithm import run_ga
from heuristics import greedy_search, random_search
from constraints import (
    calculate_weight,
    calculate_value,
    count_conflicts,
    is_valid
)


items, conflicts, capacity = generate_data()

results = []

methods = [
    ("repair", "one_point"),
    ("repair", "uniform"),
    ("penalty", "one_point"),
    ("penalty", "uniform")
]

for constraint_method, crossover_method in methods:
    print()
    print(
        "Эксперимент:",
        constraint_method,
        "+",
        crossover_method
    )

    for run in range(NUM_RUNS):
        result = run_ga(
            items,
            conflicts,
            capacity,
            seed=42 + run,
            constraint_method=constraint_method,
            crossover_method=crossover_method
        )

        solution = result["best_valid_solution"]

        if solution is None:
            weight = ""
            value = ""
            valid = False
            selected = ""
        else:
            weight = calculate_weight(solution, items)
            value = calculate_value(solution, items)
            valid = is_valid(
                solution, items, conflicts, capacity
            )
            selected = ",".join(
                str(i)
                for i, bit in enumerate(solution)
                if bit == 1
            )

        results.append({
            "algorithm": "GA",
            "constraint_method": constraint_method,
            "crossover_method": crossover_method,
            "run": run + 1,
            "value": value,
            "weight": weight,
            "valid": valid,
            "selected_items": selected
        })

        print(
            "Запуск",
            run + 1,
            "из",
            NUM_RUNS,
            "- ценность:",
            value if value != "" else "решение не найдено"
        )

print()
print("Эксперименты случайного поиска")

random_iterations = POPULATION_SIZE * GENERATIONS

for run in range(NUM_RUNS):
    result = random_search(
        items,
        conflicts,
        capacity,
        iterations=random_iterations,
        seed=42 + run
    )

    solution = result["best_solution"]

    weight = calculate_weight(solution, items)
    value = calculate_value(solution, items)
    valid = is_valid(solution, items, conflicts, capacity)

    selected = ",".join(
        str(i)
        for i, bit in enumerate(solution)
        if bit == 1
    )

    results.append({
        "algorithm": "Random search",
        "constraint_method": "repair",
        "crossover_method": "none",
        "run": run + 1,
        "value": value,
        "weight": weight,
        "valid": valid,
        "selected_items": selected
    })

    print(
        "Запуск",
        run + 1,
        "из",
        NUM_RUNS,
        "- ценность:",
        value
    )

greedy_solution = greedy_search(
    items, conflicts, capacity
)

greedy_value = calculate_value(greedy_solution, items)
greedy_weight = calculate_weight(greedy_solution, items)

results.append({
    "algorithm": "Greedy",
    "constraint_method": "direct constraints",
    "crossover_method": "none",
    "run": 1,
    "value": greedy_value,
    "weight": greedy_weight,
    "valid": is_valid(
        greedy_solution, items, conflicts, capacity
    ),
    "selected_items": ",".join(
        str(i)
        for i, bit in enumerate(greedy_solution)
        if bit == 1
    )
})

with open("experiment_results.csv", "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "algorithm",
            "constraint_method",
            "crossover_method",
            "run",
            "value",
            "weight",
            "valid",
            "selected_items"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

groups = {}

for result in results:
    key = (
        result["algorithm"],
        result["constraint_method"],
        result["crossover_method"]
    )

    groups.setdefault(key, []).append(result)

summary = []

for key, group in groups.items():
    valid_values = [
        row["value"]
        for row in group
        if row["valid"] and row["value"] != ""
    ]

    successful_runs = len(valid_values)

    if successful_runs:
        average = statistics.mean(valid_values)
        deviation = (
            statistics.pstdev(valid_values)
            if successful_runs > 1
            else 0
        )
        best = max(valid_values)
    else:
        average = ""
        deviation = ""
        best = ""

    summary.append({
        "algorithm": key[0],
        "constraint_method": key[1],
        "crossover_method": key[2],
        "runs": len(group),
        "successful_runs": successful_runs,
        "success_rate": successful_runs / len(group) * 100,
        "average_value": average,
        "std_value": deviation,
        "best_value": best
    })

with open("experiment_summary.csv", "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "algorithm",
            "constraint_method",
            "crossover_method",
            "runs",
            "successful_runs",
            "success_rate",
            "average_value",
            "std_value",
            "best_value"
        ]
    )
    writer.writeheader()
    writer.writerows(summary)

print()
print("ИТОГИ ЭКСПЕРИМЕНТОВ")
print()

for row in summary:
    print(
        row["algorithm"],
        "|",
        row["constraint_method"],
        "|",
        row["crossover_method"]
    )
    print("Успешных запусков:", row["successful_runs"], "/", row["runs"])
    print("Доля успешных запусков:", round(row["success_rate"], 2), "%")
    print("Средняя ценность:", row["average_value"])
    print("Стандартное отклонение:", row["std_value"])
    print("Лучшая ценность:", row["best_value"])
    print()

print("Результаты сохранены в experiment_results.csv")
print("Сводка сохранена в experiment_summary.csv")
