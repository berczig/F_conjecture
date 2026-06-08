"""Tests for the discrete dual-cone data on Mbar_0,9.

These check the objects against the closed-form values stated in
``f_conjecture_dual_trategy.tex`` (Section "Implementation for n=9"):

    |B| = 246, |P| = 28, |F-curves| = S(9,4) = 7770,
    A in {0,1}^{28x246}, M in Z^{246x7770}.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pytest

from flow_boost.f_conjecture.combinatorics import (
    build_dual_cone_problem,
    generate_unlabeled_set_partitions,
    to_reduced_boundary_subset,
)


@pytest.fixture(scope="module")
def problem():
    return build_dual_cone_problem(n=9)


def test_dimensions_match_strategy(problem):
    assert len(problem.boundary_subsets) == 246
    assert len(problem.pairs) == 28
    assert len(problem.f_partitions) == 7770
    assert problem.pair_incidence.shape == (28, 246)
    assert problem.f_curve_matrix.shape == (246, 7770)


def test_boundary_subset_sizes(problem):
    sizes = {len(s) for s in problem.boundary_subsets}
    assert sizes == {2, 3, 4, 5, 6, 7}
    # count per size matches C(8,k)
    from collections import Counter

    counts = Counter(len(s) for s in problem.boundary_subsets)
    for k in range(2, 8):
        assert counts[k] == comb(8, k)


def test_stirling_partition_count():
    # S(9,4) = 7770; also check a small known value S(4,2) = 7.
    assert len(generate_unlabeled_set_partitions(list(range(1, 10)), 4)) == 7770
    assert len(generate_unlabeled_set_partitions([1, 2, 3, 4], 2)) == 7


def test_partitions_are_valid(problem):
    for part in problem.f_partitions:
        assert len(part) == 4
        flat = [x for block in part for x in block]
        assert sorted(flat) == list(range(1, 10))  # partition of [9]
        assert all(len(block) >= 1 for block in part)


def test_pair_incidence_is_membership(problem):
    A = problem.pair_incidence
    assert set(np.unique(A).tolist()) <= {0.0, 1.0}
    for j, subset in enumerate(problem.boundary_subsets):
        # column sum equals number of pairs inside the subset
        assert A[:, j].sum() == comb(len(subset), 2)
    for i, (a, b) in enumerate(problem.pairs):
        for j, subset in enumerate(problem.boundary_subsets):
            expected = 1.0 if (a in subset and b in subset) else 0.0
            assert A[i, j] == expected


def test_reduced_boundary_uses_complement_without_distinguished():
    # subset containing the distinguished label 9 maps to its complement in [8].
    assert to_reduced_boundary_subset({9, 1}, n=9, distinguished=9) == tuple(
        sorted({2, 3, 4, 5, 6, 7, 8})
    )
    # singleton (after reduction) is not a boundary divisor.
    assert to_reduced_boundary_subset({1}, n=9, distinguished=9) is None
    # full minus one is fine; the trivial whole set is not.
    assert to_reduced_boundary_subset({9}, n=9, distinguished=9) is None


def test_f_curve_columns_have_exactly_three_plus_ones(problem):
    M = problem.f_curve_matrix
    pos = (M > 0).sum(axis=0)
    assert np.all(pos == 3)
    # values are only in {-1, 0, +1}
    assert set(np.unique(M).tolist()) <= {-1, 0, 1}
    # at most four -1 entries (one per part)
    neg = (M < 0).sum(axis=0)
    assert np.all(neg <= 4)


def test_f_curve_pos_triples_shape_and_consistency(problem):
    tri = problem.f_curve_pos_triples
    assert tri.shape == (7770, 3)
    M = problem.f_curve_matrix
    # each row lists exactly the +1 coordinates of the corresponding column
    for col in range(0, M.shape[1], 257):  # sample to keep the test quick
        pos = set(np.flatnonzero(M[:, col] > 0).tolist())
        assert set(tri[col].tolist()) == pos


def test_f_curve_matrix_matches_independent_intersection(problem):
    """Recompute Delta_S . F from scratch in full [9] coordinates and compare."""
    n = 9

    def divisor_key(T):
        T = frozenset(T)
        Tc = frozenset(range(1, n + 1)) - T
        return frozenset([T, Tc])

    sub_keys = [divisor_key(s) for s in problem.boundary_subsets]
    M = problem.f_curve_matrix

    for col, part in enumerate(problem.f_partitions):
        parts = [frozenset(b) for b in part]
        plus, minus = set(), set()
        for i, j in combinations(range(4), 2):
            U = parts[i] | parts[j]
            if 2 <= len(U) <= n - 2:
                plus.add(divisor_key(U))
        for blk in parts:
            if 2 <= len(blk) <= n - 2:
                minus.add(divisor_key(blk))

        expected = np.zeros(len(problem.boundary_subsets), dtype=int)
        for idx, key in enumerate(sub_keys):
            if key in plus:
                expected[idx] = 1
            elif key in minus:
                expected[idx] = -1

        assert np.array_equal(expected, M[:, col].astype(int)), f"column {col} mismatch"


def test_relabeling_symmetry_preserves_matrix_columns(problem):
    """The construction is S_8-equivariant: relabeling [8] permutes columns of M,
    so the multiset of columns is invariant. Spot-check one transposition."""
    M = problem.f_curve_matrix
    subset_index = problem.subset_to_index

    # swap labels 1 and 2 in [8]; 9 is fixed.
    def perm(x):
        return {1: 2, 2: 1}.get(x, x)

    # permutation of boundary-subset rows induced by the relabeling
    row_perm = np.empty(len(problem.boundary_subsets), dtype=int)
    for i, s in enumerate(problem.boundary_subsets):
        row_perm[i] = subset_index[tuple(sorted(perm(x) for x in s))]

    permuted_cols = {tuple(M[row_perm, c].tolist()) for c in range(M.shape[1])}
    original_cols = {tuple(M[:, c].tolist()) for c in range(M.shape[1])}
    assert permuted_cols == original_cols
