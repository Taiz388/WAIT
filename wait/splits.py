"""Build the paper's stratified, scenario-disjoint experience and test split."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

SEED = 20261218
CELLS = {
    'alfworld/valid_seen': (140, 56), 'alfworld/valid_unseen': (134, 54),
    'sciworld/test': (90, 36), 'webshop/test': (500, 200),
    'appworld/test_normal': (168, 67), 'appworld/test_challenge': (417, 167),
}

# Integer form of the original seeded RNG state, kept stable across the rename.
FROZEN_SPLIT_SEED = 0x776d61682d70332d76332d36302d34303a32303236313231383c46264c0ffdfdc232565205f1baa8ffe5963cb3ab9096ad34908d018d23c14bc2b0577d0bebad09cf5256a95ec70fca661eb4fe3765b824b75a6c104af2e497


def family(cell, task_id):
    if cell.startswith('alfworld/'):
        return task_id.split('/')[1].split('-', 1)[0]
    if cell.startswith('sciworld/'):
        return task_id.split(':', 1)[0]
    return 'shopping'


def scenario(task_id):
    prefix, separator, variation = task_id.rpartition('_')
    if not prefix or not separator or not variation.isdecimal():
        raise ValueError(f'Unexpected AppWorld task ID: {task_id}')
    return prefix


def stratified(cell, ids, count, rng):
    groups = defaultdict(list)
    for task_id in sorted(ids):
        groups[family(cell, task_id)].append(task_id)
    quotas = {key: len(group) * count // len(ids) for key, group in groups.items()}
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda key: -(len(groups[key]) * count % len(ids)))
    for key in order[:count - sum(quotas.values())]:
        quotas[key] += 1
    return {item for key, group in groups.items() for item in rng.sample(group, quotas[key])}


def appworld_tests(universe, rng):
    cells = [cell for cell in CELLS if cell.startswith('appworld/')]
    groups = defaultdict(lambda: [set(), set()])
    for index, cell in enumerate(cells):
        for task_id in universe[cell]:
            groups[scenario(task_id)][index].add(task_id)
    order = sorted(groups)
    rng.shuffle(order)
    reachable = {(0, 0): 0}
    for index, group in enumerate(order):
        left, right = map(len, groups[group])
        for (a, b), selected in list(reachable.items()):
            reachable.setdefault((a + left, b + right), selected | (1 << index))
    targets = [CELLS[cell][1] for cell in cells]
    best = min(reachable, key=lambda counts: sum(abs(x - y) for x, y in zip(counts, targets)))
    return {
        cell: {task_id for i, group in enumerate(order) if reachable[best] & (1 << i)
               for task_id in groups[group][index]}
        for index, cell in enumerate(cells)
    }


def build_split(universe):
    if set(universe) != set(CELLS):
        raise ValueError("Provide the six benchmark splits")
    for cell, (size, _) in CELLS.items():
        task_ids = universe[cell]
        if len(task_ids) != size or len(set(task_ids)) != size:
            raise ValueError(f"Unexpected task coverage for {cell}")
    rng = random.Random(FROZEN_SPLIT_SEED)
    tests = appworld_tests(universe, rng)
    tests.update({
        cell: stratified(cell, universe[cell], size, rng)
        for cell, (_, size) in CELLS.items() if cell not in tests
    })
    if sum(map(len, tests.values())) != 580:
        raise ValueError("Expected 580 held-out tasks with whole AppWorld scenarios")
    return {
        "name": "wait-p3-v3-60-40",
        "seed": SEED,
        "splits": {
            cell: {
                "source_ids": sorted(set(universe[cell]) - tests[cell]),
                "test_ids": sorted(tests[cell]),
            }
            for cell in CELLS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_ids", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest = build_split(json.loads(args.task_ids.read_text(encoding="utf8")))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("x", encoding="utf8") as output:
        json.dump(manifest, output, indent=2)


if __name__ == "__main__":
    main()
