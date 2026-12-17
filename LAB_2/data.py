
import random
from config import SEED, NUM_ITEMS, NUM_CONFLICTS


def generate_data():
    rng = random.Random(SEED)

    items = []

    for i in range(NUM_ITEMS):
        weight = rng.randint(5, 30)
        value = rng.randint(10, 100)

        items.append({
            "id": i,
            "weight": weight,
            "value": value
        })

    all_pairs = [
        (i, j)
        for i in range(NUM_ITEMS)
        for j in range(i + 1, NUM_ITEMS)
    ]

    conflicts = rng.sample(all_pairs, NUM_CONFLICTS)

    capacity = int(sum(item["weight"] for item in items) * 0.35)

    return items, conflicts, capacity
