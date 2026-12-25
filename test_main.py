"""Tests for main.py: brute-force comparison, edges, file I/O, benchmark.

Run:  python3 test_main.py          (correctness)
      python3 test_main.py --bench  (simulated hidden-style batches)
"""

import os
import random
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import solve_batch, solve_instance


def brute(universe_size, masks):
    full = (1 << universe_size) - 1
    union = 0
    for mask in masks:
        union |= mask
    if union != full:
        return -1
    infinity = 10 ** 9
    best = [infinity] * (1 << universe_size)
    best[0] = 0
    for covered in range(1 << universe_size):
        if best[covered] == infinity:
            continue
        for mask in masks:
            nxt = covered | mask
            if best[nxt] > best[covered] + 1:
                best[nxt] = best[covered] + 1
    return best[full]


def mask_of(elements):
    mask = 0
    for element in elements:
        mask |= 1 << element
    return mask


def test_random_small():
    rng = random.Random(20261225)
    cases = 0
    for _ in range(3000):
        universe = rng.randint(1, 14)
        count = rng.randint(1, 20)
        density = rng.choice([0.1, 0.25, 0.4, 0.6])
        masks = []
        for _ in range(count):
            mask = 0
            for element in range(universe):
                if rng.random() < density:
                    mask |= 1 << element
            masks.append(mask)
        if masks and rng.random() < 0.3:
            masks.append(rng.choice(masks))  # duplicate subset
        expected = brute(universe, masks)
        got = solve_instance(universe, masks)
        assert got == expected, (universe, masks, expected, got)
        cases += 1
    # Fixed-size subsets, the shape the hidden makers mostly draw.
    for _ in range(1500):
        universe = rng.randint(4, 16)
        size = rng.randint(1, min(8, universe))
        count = rng.randint(1, 24)
        masks = [
            mask_of(rng.sample(range(universe), size))
            for _ in range(count)
        ]
        expected = brute(universe, masks)
        got = solve_instance(universe, masks)
        assert got == expected, (universe, masks, expected, got)
        cases += 1
    print("random small vs brute force: %d cases ok" % cases)


def test_edges():
    assert solve_instance(1, [0]) == -1
    assert solve_instance(1, [0, 1, 0, 1]) == 1
    assert solve_instance(8, [mask_of(range(8))]) == 1
    assert solve_instance(40, [mask_of(range(39))]) == -1
    assert solve_instance(31, [0] * 32) == -1
    # 40 singletons plus duplicates.
    masks = [1 << i for i in range(40)] + [1 << i for i in range(24)]
    assert solve_instance(40, masks) == 40
    # Two halves plus greedy traps.
    masks = [mask_of(range(15)), mask_of(range(15, 30))]
    masks += [mask_of([i, i + 15]) for i in range(15)]
    assert solve_instance(30, masks) == 2
    # Chain of pairs: least cover overlaps.
    masks = [mask_of([i, i + 1]) for i in range(38)]
    masks += masks[:16]
    assert solve_instance(39, masks) == 20
    # Star: 13 pairs sharing element 0.
    masks = [mask_of([0, i]) for i in range(1, 14)]
    assert solve_instance(14, masks) == 13
    # One subset missing two elements.
    assert solve_instance(40, [mask_of(range(38))]) == -1
    # Empty subsets mixed in.
    assert solve_instance(3, [0, mask_of([0, 1]), 0, mask_of([2])]) == 2
    print("edge cases ok")


def test_file_io():
    here = os.path.dirname(os.path.abspath(__file__))
    before = sorted(os.listdir(here))
    with tempfile.TemporaryDirectory() as tmp:
        input_dir = os.path.join(tmp, "in")
        output_dir = os.path.join(tmp, "out")
        os.mkdir(input_dir)
        os.mkdir(output_dir)
        with open(os.path.join(input_dir, "case1.in"), "w") as handle:
            handle.write("2\n3 3\n2 0 1\n1 2\n0\n2 2\n1 0\n1 0\n")
        env = dict(os.environ)
        env["MAKEFUN_INPUT_DIR"] = input_dir
        env["MAKEFUN_OUTPUT_DIR"] = output_dir
        subprocess.run(
            [sys.executable, "-P", "-s", os.path.join(here, "main.py")],
            env=env, check=True, cwd=tmp,
        )
        with open(os.path.join(output_dir, "case1.out")) as handle:
            assert handle.read() == "2\n-1\n"
    assert sorted(os.listdir(here)) == before, "runtime wrote beside script"
    print("file I/O ok, nothing written beside the script")


def fix_uncovered(rng, universe, masks):
    covered = set()
    for mask in masks:
        for element in range(universe):
            if mask >> element & 1:
                covered.add(element)
    for element in range(universe):
        if element not in covered:
            index = rng.randrange(len(masks))
            masks[index] |= 1 << element
    return masks


def make_instance(rng, kind):
    if kind == "sizes5":
        universe, count, size = 35, 55, 5
        masks = [mask_of(rng.sample(range(universe), size))
                 for _ in range(count)]
    elif kind == "sizes-range":
        universe, count = 40, 64
        masks = [mask_of(rng.sample(range(universe), rng.randint(5, 10)))
                 for _ in range(count)]
    elif kind == "sizes3":
        universe, count, size = 30, 50, 3
        masks = [mask_of(rng.sample(range(universe), size))
                 for _ in range(count)]
    elif kind == "chance":
        universe, count = 40, 64
        masks = []
        for _ in range(count):
            mask = 0
            for element in range(universe):
                if rng.random() < 0.15:
                    mask |= 1 << element
            masks.append(mask)
    elif kind == "hidden-cover":
        parts, size = 8, 5
        universe = parts * size
        elements = list(range(universe))
        rng.shuffle(elements)
        masks = [mask_of(elements[i * size:(i + 1) * size])
                 for i in range(parts)]
        masks += [mask_of(rng.sample(range(universe), size))
                  for _ in range(48)]
        rng.shuffle(masks)
        count = len(masks)
    elif kind == "neighborhood":
        universe = 36
        neighbors = [set() for _ in range(universe)]
        for i in range(universe):
            for step in (1, 2, 7):
                j = (i + step) % universe
                neighbors[i].add(j)
                neighbors[j].add(i)
        masks = [mask_of([i] + sorted(neighbors[i]))
                 for i in range(universe)]
        masks += [mask_of(rng.sample(range(universe), 7))
                  for _ in range(24)]
        rng.shuffle(masks)
        count = len(masks)
    elif kind == "fixed-count":
        universe, count, size = 36, 54, 4
        # Each element in exactly 6 subsets: 6 shuffled rounds of slots.
        slots = []
        for _ in range(6):
            round_elements = list(range(universe))
            rng.shuffle(round_elements)
            slots += round_elements
        masks = [0] * count
        for slot, element in enumerate(slots):
            masks[slot % count] |= 1 << element
        masks = [mask if mask else mask_of(rng.sample(range(universe), size))
                 for mask in masks]
    else:  # small
        universe = rng.randint(10, 24)
        count = rng.randint(10, 24)
        masks = []
        for _ in range(count):
            size = rng.randint(1, universe // 2)
            masks.append(mask_of(rng.sample(range(universe), size)))
    masks = fix_uncovered(rng, universe, masks)
    if rng.random() < 0.15:  # make impossible: drop one element entirely
        victim = rng.randrange(universe)
        masks = [mask & ~(1 << victim) for mask in masks]
    return universe, masks


def bench():
    kinds = ["sizes5", "sizes-range", "sizes3", "chance",
             "hidden-cover", "neighborhood", "fixed-count", "small"]
    rng = random.Random(987654321)
    # One mixed batch of 60, like a hidden test.
    instances = [make_instance(rng, kinds[i % len(kinds)])
                 for i in range(60)]
    numbers = [len(instances)]
    for universe, masks in instances:
        numbers += [universe, len(masks)]
        for mask in masks:
            elements = [e for e in range(universe) if mask >> e & 1]
            numbers.append(len(elements))
            numbers += elements
    start = time.perf_counter()
    answers = solve_batch(numbers)
    elapsed = time.perf_counter() - start
    print("mixed batch of 60: %.3fs, answers %s" % (elapsed, answers))
    for kind in kinds:
        batch = [make_instance(rng, kind) for _ in range(60)]
        worst = 0.0
        start = time.perf_counter()
        for universe, masks in batch:
            one = time.perf_counter()
            solve_instance(universe, masks)
            worst = max(worst, time.perf_counter() - one)
        print("%-14s 60 instances: %.3fs total, worst %.3fs"
              % (kind, time.perf_counter() - start, worst))


if __name__ == "__main__":
    if "--bench" in sys.argv:
        bench()
    else:
        test_random_small()
        test_edges()
        test_file_io()
        print("all tests passed")
