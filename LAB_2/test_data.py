
from data import generate_data
from constraints import (
    calculate_weight,
    calculate_value,
    count_conflicts,
    is_valid,
    repair_solution
)


items, conflicts, capacity = generate_data()

solution = [1] * len(items)

print("Количество предметов:", len(items))
print("Количество конфликтующих пар:", len(conflicts))
print("Вместимость рюкзака:", capacity)
print()

print("Вес всех предметов:", calculate_weight(solution, items))
print("Ценность всех предметов:", calculate_value(solution, items))
print("Количество конфликтов:", count_conflicts(solution, conflicts))
print("Решение допустимо:", is_valid(solution, items, conflicts, capacity))

repaired = repair_solution(solution, items, conflicts, capacity)

print()
print("После ремонта:")
print("Выбранные предметы:", [i for i, x in enumerate(repaired) if x == 1])
print("Общий вес:", calculate_weight(repaired, items))
print("Общая ценность:", calculate_value(repaired, items))
print("Количество конфликтов:", count_conflicts(repaired, conflicts))
print("Решение допустимо:", is_valid(repaired, items, conflicts, capacity))
