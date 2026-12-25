"""Exact minimum set cover, solved as fast as possible.

Each instance is reduced to integer bitmasks.  A greedy cover gives an
upper bound; ceiling, subset-size and element-packing bounds give a
lower bound.  When they differ, an iterative-deepening depth-first
search decides whether a cover of k subsets exists for k = lower bound,
lower bound + 1, ...  The search branches on the uncovered element held
by the fewest subsets (elements are renumbered by that frequency, so it
is the lowest set bit), prunes with a dynamic maximum-gain bound, drops
dominated branching options, and memoises failed uncovered sets.
"""

import os


def solve_instance(universe_size, raw_masks):
    """Return the fewest subsets covering the universe, or -1."""
    full = (1 << universe_size) - 1
    union = 0
    masks = []
    seen = set()
    for mask in raw_masks:
        union |= mask
        if mask and mask not in seen:
            seen.add(mask)
            masks.append(mask)
    if union != full:
        return -1
    if full in seen:
        return 1

    # Renumber elements by ascending frequency: the lowest set bit of any
    # uncovered mask is then an element held by the fewest subsets, which
    # is both the branching element and a good first packing pick.
    frequency = [0] * universe_size
    for mask in masks:
        rest = mask
        while rest:
            bit = rest & -rest
            frequency[bit.bit_length() - 1] += 1
            rest ^= bit
    order = sorted(range(universe_size), key=frequency.__getitem__)
    position = [0] * universe_size
    for new_index, old_index in enumerate(order):
        position[old_index] = new_index
    renumbered = []
    for mask in masks:
        new_mask = 0
        rest = mask
        while rest:
            bit = rest & -rest
            new_mask |= 1 << position[bit.bit_length() - 1]
            rest ^= bit
        renumbered.append(new_mask)
    masks = renumbered
    masks.sort(key=int.bit_count, reverse=True)
    sizes = [mask.bit_count() for mask in masks]
    max_size = sizes[0]

    # Greedy cover: an upper bound.
    uncovered = full
    upper = 0
    while uncovered:
        best_mask = 0
        best_gain = -1
        remaining = uncovered.bit_count()
        for mask in masks:
            gain = (mask & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best_mask = mask
                if gain == max_size or gain == remaining:
                    break
        uncovered &= ~best_mask
        upper += 1

    # Lower bounds: ceiling, largest subset sizes, element packing.
    lower = -(-universe_size // max_size)
    total = 0
    for index, size in enumerate(sizes):
        total += size
        if total >= universe_size:
            if index + 1 > lower:
                lower = index + 1
            break

    element_sets = [[] for _ in range(universe_size)]
    conflict = [0] * universe_size
    for mask in masks:
        rest = mask
        while rest:
            bit = rest & -rest
            element = bit.bit_length() - 1
            element_sets[element].append(mask)
            conflict[element] |= mask
            rest ^= bit

    # Packing bound, greedily from every starting element: elements no
    # two of which share a subset each need a different subset.
    for start in range(universe_size):
        rest = full & ~conflict[start]
        packing = 1
        while rest:
            element = (rest & -rest).bit_length() - 1
            packing += 1
            rest &= ~conflict[element]
        if packing > lower:
            lower = packing
    if lower >= upper:
        return upper

    mask_sizes = list(zip(masks, sizes))
    failed = {}

    def search(uncovered, picks_left):
        if not uncovered:
            return True
        if picks_left == 0:
            return False
        count = uncovered.bit_count()
        if picks_left == 1:
            for mask, size in mask_sizes:
                if size < count:
                    break
                if mask & uncovered == uncovered:
                    return True
            return False

        # Maximum-gain bound: even the best subset must gain enough.
        # The true maximum is needed below to filter branching picks,
        # so the scan only stops when the descending sizes prove no
        # later subset can beat the best gain seen.
        need = -(-count // picks_left)
        max_gain = 0
        for mask, size in mask_sizes:
            if size <= max_gain:
                break
            gain = (mask & uncovered).bit_count()
            if gain > max_gain:
                max_gain = gain
        if max_gain < need:
            return False

        if failed.get(uncovered, -1) >= picks_left:
            return False

        # Branch on the uncovered element held by the fewest subsets.
        # This pick must gain enough that the rest can still finish:
        # later gains never exceed the current maximum gain.
        element = (uncovered & -uncovered).bit_length() - 1
        min_gain = count - (picks_left - 1) * max_gain
        candidates = []
        for mask in element_sets[element]:
            covered = mask & uncovered
            if covered.bit_count() >= min_gain:
                candidates.append(covered)

        tried = []
        for covered in candidates:
            for other in tried:
                if not covered & ~other:
                    break
            else:
                tried.append(covered)
                if search(uncovered ^ covered, picks_left - 1):
                    return True
        if failed.get(uncovered, -1) < picks_left:
            failed[uncovered] = picks_left
        return False

    for picks in range(lower, upper):
        if search(full, picks):
            return picks
    return upper


def solve_batch(numbers):
    """Solve a whole batch given as a flat list of integers."""
    answers = []
    index = 0
    instances = numbers[index]
    index += 1
    for _ in range(instances):
        universe_size = numbers[index]
        subset_count = numbers[index + 1]
        index += 2
        masks = []
        for _ in range(subset_count):
            size = numbers[index]
            index += 1
            mask = 0
            for _ in range(size):
                mask |= 1 << numbers[index]
                index += 1
            masks.append(mask)
        answers.append(solve_instance(universe_size, masks))
    return answers


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(
        name for name in os.listdir(input_dir) if name.endswith(".in")
    )
    if not names:
        names = sorted(os.listdir(input_dir))
    name = names[0]
    with open(os.path.join(input_dir, name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    answers = solve_batch(numbers)
    if name.endswith(".in"):
        output_name = name[:-3] + ".out"
    else:
        output_name = name + ".out"
    with open(os.path.join(output_dir, output_name), "w") as handle:
        handle.write("\n".join(map(str, answers)))
        handle.write("\n")


if __name__ == "__main__":
    main()
