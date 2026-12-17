
import random

from config import (
    POPULATION_SIZE,
    GENERATIONS,
    CROSSOVER_PROBABILITY,
    MUTATION_PROBABILITY,
    TOURNAMENT_SIZE,
    ELITE_SIZE
)

from constraints import (
    calculate_value,
    is_valid,
    evaluate_with_penalty,
    repair_solution
)


def create_individual(num_items, rng):
    return [
        rng.randint(0, 1)
        for _ in range(num_items)
    ]


def crossover(parent1, parent2, rng, method="one_point"):
    size = len(parent1)

    if method == "one_point":
        point = rng.randint(1, size - 1)

        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]

    elif method == "uniform":
        child1 = []
        child2 = []

        for i in range(size):
            if rng.random() < 0.5:
                child1.append(parent1[i])
                child2.append(parent2[i])
            else:
                child1.append(parent2[i])
                child2.append(parent1[i])

    else:
        raise ValueError("Unknown crossover method")

    return child1, child2


def mutate(individual, rng):
    mutated = individual[:]

    for i in range(len(mutated)):
        if rng.random() < MUTATION_PROBABILITY:
            mutated[i] = 1 - mutated[i]

    return mutated


def tournament_selection(population, fitnesses, rng):
    candidates = rng.sample(
        range(len(population)),
        TOURNAMENT_SIZE
    )

    best_index = max(
        candidates,
        key=lambda i: fitnesses[i]
    )

    return population[best_index][:]


def run_ga(
    items,
    conflicts,
    capacity,
    seed=42,
    constraint_method="repair",
    crossover_method="one_point"
):
    rng = random.Random(seed)
    num_items = len(items)

    population = [
        create_individual(num_items, rng)
        for _ in range(POPULATION_SIZE)
    ]

    if constraint_method == "repair":
        population = [
            repair_solution(ind, items, conflicts, capacity)
            for ind in population
        ]

    elif constraint_method != "penalty":
        raise ValueError("Unknown constraint method")

    def get_fitness(individual):
        if constraint_method == "penalty":
            return evaluate_with_penalty(
                individual, items, conflicts, capacity
            )

        return calculate_value(individual, items)

    best_solution = None
    best_fitness = float("-inf")
    best_valid_solution = None
    best_valid_value = float("-inf")
    history = []

    for generation in range(GENERATIONS):
        fitnesses = [
            get_fitness(ind)
            for ind in population
        ]

        generation_best_index = max(
            range(len(population)),
            key=lambda i: fitnesses[i]
        )

        generation_best = population[generation_best_index]
        generation_best_fitness = fitnesses[generation_best_index]

        if generation_best_fitness > best_fitness:
            best_fitness = generation_best_fitness
            best_solution = generation_best[:]

        for individual in population:
            if is_valid(individual, items, conflicts, capacity):
                value = calculate_value(individual, items)

                if value > best_valid_value:
                    best_valid_value = value
                    best_valid_solution = individual[:]

        history.append(best_valid_value)

        ranked_indices = sorted(
            range(len(population)),
            key=lambda i: fitnesses[i],
            reverse=True
        )

        new_population = [
            population[i][:]
            for i in ranked_indices[:ELITE_SIZE]
        ]

        while len(new_population) < POPULATION_SIZE:
            parent1 = tournament_selection(
                population, fitnesses, rng
            )
            parent2 = tournament_selection(
                population, fitnesses, rng
            )

            if rng.random() < CROSSOVER_PROBABILITY:
                child1, child2 = crossover(
                    parent1,
                    parent2,
                    rng,
                    crossover_method
                )
            else:
                child1 = parent1[:]
                child2 = parent2[:]

            child1 = mutate(child1, rng)
            child2 = mutate(child2, rng)

            if constraint_method == "repair":
                child1 = repair_solution(
                    child1, items, conflicts, capacity
                )
                child2 = repair_solution(
                    child2, items, conflicts, capacity
                )

            new_population.append(child1)

            if len(new_population) < POPULATION_SIZE:
                new_population.append(child2)

        population = new_population

    for individual in population:
        if is_valid(individual, items, conflicts, capacity):
            value = calculate_value(individual, items)

            if value > best_valid_value:
                best_valid_value = value
                best_valid_solution = individual[:]

    return {
        "best_solution": best_solution,
        "best_fitness": best_fitness,
        "best_valid_solution": best_valid_solution,
        "best_valid_value": best_valid_value,
        "history": history
    }
