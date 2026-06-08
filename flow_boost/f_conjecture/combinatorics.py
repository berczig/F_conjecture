from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np


@dataclass
class DualConeProblem:
    """Discrete data for the dual-cone formulation on Mbar_0,n."""

    n: int
    distinguished: int
    boundary_subsets: list[tuple[int, ...]]
    pairs: list[tuple[int, int]]
    pair_incidence: np.ndarray
    f_partitions: list[tuple[tuple[int, ...], ...]]
    f_curve_matrix: np.ndarray | None
    # For each F-curve, the coordinates where its reduced class equals +1 (a union of
    # two partition parts). Every column has exactly three such coordinates. Shape
    # (num_f_curves, 3). None when F-curves are not built.
    f_curve_pos_triples: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.subset_to_index: dict[tuple[int, ...], int] = {
            subset: i for i, subset in enumerate(self.boundary_subsets)
        }

    def count_critical_triples(self, support_indices: Iterable[int]) -> int:
        """Number of F-curves whose three +1 coordinates all lie inside the support.

        If this is positive the support is *critical*: that single F-curve column is
        already nonpositive outside the support (its other entries are -1/0), so it
        witnesses criticality without any LP. A zero count is necessary but not
        sufficient for noncriticality (combinations of F-curves can still witness it),
        so triple-free supports must still be checked by ``criticality_oracle``.
        """
        if self.f_curve_pos_triples is None:
            raise ValueError("count_critical_triples requires F-curve data.")
        mask = np.zeros(len(self.boundary_subsets), dtype=bool)
        mask[list(support_indices)] = True
        tri = self.f_curve_pos_triples
        inside = mask[tri[:, 0]] & mask[tri[:, 1]] & mask[tri[:, 2]]
        return int(inside.sum())

    def contains_critical_triple(self, support_indices: Iterable[int]) -> bool:
        """LP-free sufficient test for criticality (see ``count_critical_triples``)."""
        return self.count_critical_triples(support_indices) > 0


def build_boundary_subsets(n_minus_one: int, min_size: int = 2, max_size: int | None = None) -> list[tuple[int, ...]]:
    """Return all reduced boundary subsets of [n-1] with size in [min_size, max_size]."""
    if max_size is None:
        max_size = n_minus_one - 1

    base = list(range(1, n_minus_one + 1))
    subsets: list[tuple[int, ...]] = []
    for k in range(min_size, max_size + 1):
        for subset in combinations(base, k):
            subsets.append(subset)
    return subsets


def build_pairs(n_minus_one: int) -> list[tuple[int, int]]:
    """Return all 2-subsets of [n-1]."""
    return list(combinations(range(1, n_minus_one + 1), 2))


def build_pair_incidence_matrix(
    boundary_subsets: Sequence[tuple[int, ...]],
    pairs: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Build A_{pair, subset} = 1 iff the pair is contained in the subset."""
    pair_index = {pair: i for i, pair in enumerate(pairs)}
    matrix = np.zeros((len(pairs), len(boundary_subsets)), dtype=float)

    for j, subset in enumerate(boundary_subsets):
        subset_set = set(subset)
        for pair in combinations(subset, 2):
            i = pair_index[pair]
            if pair[0] in subset_set and pair[1] in subset_set:
                matrix[i, j] = 1.0

    return matrix


def generate_unlabeled_set_partitions(elements: Sequence[int], num_blocks: int) -> list[tuple[tuple[int, ...], ...]]:
    """Generate all unlabeled set partitions of elements into exactly num_blocks nonempty blocks."""
    ordered = sorted(elements)
    blocks: list[list[int]] = []
    out: list[tuple[tuple[int, ...], ...]] = []

    def backtrack(i: int) -> None:
        if i == len(ordered):
            if len(blocks) == num_blocks:
                out.append(tuple(tuple(block) for block in blocks))
            return

        value = ordered[i]

        # Try putting value into an existing block.
        for b in range(len(blocks)):
            blocks[b].append(value)
            backtrack(i + 1)
            blocks[b].pop()

        # Start a fresh block at the end to avoid block-order duplicates.
        if len(blocks) < num_blocks:
            blocks.append([value])
            backtrack(i + 1)
            blocks.pop()

    backtrack(0)
    return out


def to_reduced_boundary_subset(full_subset: Iterable[int], n: int, distinguished: int) -> tuple[int, ...] | None:
    r"""Map a full subset of [n] to its reduced representative in [n]\{distinguished}."""
    subset = set(full_subset)
    universe = set(range(1, n + 1))

    if distinguished in subset:
        reduced = sorted(universe - subset)
    else:
        reduced = sorted(subset)

    if distinguished in reduced:
        return None

    if len(reduced) < 2 or len(reduced) > n - 2:
        return None

    return tuple(reduced)


def _partition_intersection_vector(
    partition: tuple[tuple[int, ...], ...],
    subset_to_index: dict[tuple[int, ...], int],
    n: int,
    distinguished: int,
) -> np.ndarray:
    vec = np.zeros(len(subset_to_index), dtype=np.int8)
    parts = [set(block) for block in partition]

    # +1 terms: reduced divisor equals union of two partition parts (up to complement).
    plus_coords: set[int] = set()
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            reduced = to_reduced_boundary_subset(parts[i] | parts[j], n=n, distinguished=distinguished)
            if reduced is None:
                continue
            idx = subset_to_index.get(reduced)
            if idx is not None:
                plus_coords.add(idx)

    # -1 terms: reduced divisor equals one partition part (up to complement).
    minus_coords: set[int] = set()
    for part in parts:
        reduced = to_reduced_boundary_subset(part, n=n, distinguished=distinguished)
        if reduced is None:
            continue
        idx = subset_to_index.get(reduced)
        if idx is not None:
            minus_coords.add(idx)

    for idx in plus_coords:
        vec[idx] = 1

    for idx in minus_coords:
        if vec[idx] == 0:
            vec[idx] = -1

    return vec


def build_f_curve_matrix(
    boundary_subsets: Sequence[tuple[int, ...]],
    n: int,
    distinguished: int,
    partitions: Sequence[tuple[tuple[int, ...], ...]],
) -> np.ndarray:
    """Build reduced boundary-intersection matrix M with one column per F-curve partition."""
    subset_to_index = {subset: i for i, subset in enumerate(boundary_subsets)}
    matrix = np.zeros((len(boundary_subsets), len(partitions)), dtype=np.int8)

    for col, partition in enumerate(partitions):
        matrix[:, col] = _partition_intersection_vector(
            partition=partition,
            subset_to_index=subset_to_index,
            n=n,
            distinguished=distinguished,
        )

    return matrix


def build_f_curve_pos_triples(f_curve_matrix: np.ndarray) -> np.ndarray:
    """Extract, per F-curve column, the three coordinates carrying a +1 entry."""
    num_f = f_curve_matrix.shape[1]
    triples = np.empty((num_f, 3), dtype=np.int64)
    for col in range(num_f):
        pos = np.flatnonzero(f_curve_matrix[:, col] > 0)
        if pos.size != 3:
            raise ValueError(
                f"F-curve column {col} has {pos.size} positive entries, expected 3."
            )
        triples[col] = pos
    return triples


def build_dual_cone_problem(
    n: int = 9,
    distinguished: int | None = None,
    include_f_curves: bool = True,
    max_f_curves: int | None = None,
    random_seed: int = 0,
) -> DualConeProblem:
    """Build the data of the dual-cone search problem used in the FlowBoost loop."""
    if distinguished is None:
        distinguished = n

    if not (1 <= distinguished <= n):
        raise ValueError("distinguished must be in [1, n].")

    n_minus_one = n - 1
    boundary_subsets = build_boundary_subsets(n_minus_one=n_minus_one, min_size=2, max_size=n_minus_one - 1)
    pairs = build_pairs(n_minus_one=n_minus_one)
    pair_incidence = build_pair_incidence_matrix(boundary_subsets=boundary_subsets, pairs=pairs)

    partitions: list[tuple[tuple[int, ...], ...]] = []
    f_curve_matrix: np.ndarray | None = None
    f_curve_pos_triples: np.ndarray | None = None

    if include_f_curves:
        partitions = generate_unlabeled_set_partitions(elements=list(range(1, n + 1)), num_blocks=4)
        if max_f_curves is not None and max_f_curves < len(partitions):
            rng = np.random.default_rng(random_seed)
            keep = sorted(rng.choice(len(partitions), size=max_f_curves, replace=False).tolist())
            partitions = [partitions[i] for i in keep]

        f_curve_matrix = build_f_curve_matrix(
            boundary_subsets=boundary_subsets,
            n=n,
            distinguished=distinguished,
            partitions=partitions,
        )
        f_curve_pos_triples = build_f_curve_pos_triples(f_curve_matrix)

    return DualConeProblem(
        n=n,
        distinguished=distinguished,
        boundary_subsets=boundary_subsets,
        pairs=pairs,
        pair_incidence=pair_incidence,
        f_partitions=partitions,
        f_curve_matrix=f_curve_matrix,
        f_curve_pos_triples=f_curve_pos_triples,
    )
