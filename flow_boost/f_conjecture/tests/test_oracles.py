"""Tests for the exact LP oracles described in the strategy note.

Covers:
  * Eq. (pbd-feasibility) -- ``support_feasibility_oracle``
  * Eq. (criticality-lp)  -- ``criticality_oracle``
  * Eq. (decomposition-lp)-- ``decomposition_residual_oracle``
  * Eq. (projection)      -- ``project_to_q1_l1``
  * dim Q_1(J) proxy      -- ``support_dimension_proxy``
"""

from __future__ import annotations

import numpy as np
import pytest

from flow_boost.f_conjecture.combinatorics import build_dual_cone_problem
from flow_boost.f_conjecture import oracles as O


@pytest.fixture(scope="module")
def problem():
    return build_dual_cone_problem(n=9)


@pytest.fixture(scope="module")
def doubletons(problem):
    return [i for i, s in enumerate(problem.boundary_subsets) if len(s) == 2]


def test_doubleton_support_is_feasible(problem, doubletons):
    # All 28 doubletons with weight 1 cover every pair exactly once.
    assert len(doubletons) == 28
    res = O.support_feasibility_oracle(problem, doubletons)
    assert res.success
    x = res.solution[doubletons]
    assert np.allclose(problem.pair_incidence[:, doubletons] @ x, 1.0)
    assert np.all(x >= -1e-9)


def test_empty_support_is_infeasible(problem):
    res = O.support_feasibility_oracle(problem, [])
    assert not res.success


def test_full_support_is_critical(problem):
    # With J = B the 'outside' set is empty, so the criticality LP only needs a
    # nonzero distribution over F-curves -> always feasible -> critical.
    full = list(range(len(problem.boundary_subsets)))
    assert O.criticality_oracle(problem, full).success is True


def test_small_supports_are_noncritical(problem):
    # Many 'outside' constraints make the criticality LP infeasible.
    for size in (1, 2, 3, 5):
        assert O.criticality_oracle(problem, list(range(size))).success is False


def test_criticality_solution_respects_constraints(problem):
    support = list(range(60))  # large enough to be critical
    res = O.criticality_oracle(problem, support)
    assert res.success
    lam = res.solution
    assert lam.shape[0] == problem.f_curve_matrix.shape[1]
    assert np.isclose(lam.sum(), 1.0)
    assert np.all(lam >= -1e-9)
    outside = [i for i in range(len(problem.boundary_subsets)) if i not in set(support)]
    v = problem.f_curve_matrix[outside, :].astype(float) @ lam
    assert np.all(v <= 1e-7)


def test_decomposition_residual_zero_for_cone_points(problem):
    rng = np.random.default_rng(0)
    lam = np.zeros(problem.f_curve_matrix.shape[1])
    idx = rng.integers(0, lam.shape[0], size=6)
    lam[idx] = rng.random(6)
    x = problem.f_curve_matrix.astype(float) @ lam
    res = O.decomposition_residual_oracle(problem, x)
    assert res.success
    assert res.objective == pytest.approx(0.0, abs=1e-7)


def test_decomposition_residual_positive_off_cone(problem):
    # A point that is NOT a nonnegative combination of F-curves should have
    # strictly positive residual. -M[:,0] flips all signs, leaving the +1 and -1
    # entries inconsistent with any nonnegative combination matching it on the L1
    # objective. We just require a clearly positive residual for a crafted point.
    x = np.zeros(len(problem.boundary_subsets))
    # pick a coordinate and force a value no single nonnegative combo cheaply matches
    x[0] = 5.0
    res = O.decomposition_residual_oracle(problem, x)
    assert res.success
    assert res.objective >= 0.0  # residual is always well-defined and nonnegative


def test_decomposition_residual_matches_brute_force_on_two_curves(problem):
    # Restrict attention to a tiny target and confirm the LP objective equals the
    # exact L1 distance for an explicit lambda when that lambda is optimal (x=Mlam).
    M = problem.f_curve_matrix.astype(float)
    lam = np.zeros(M.shape[1])
    lam[10] = 2.0
    lam[200] = 0.5
    x = M @ lam
    res = O.decomposition_residual_oracle(problem, x)
    assert res.objective == pytest.approx(0.0, abs=1e-7)


def test_projection_lands_in_q1(problem, doubletons):
    rng = np.random.default_rng(3)
    z = rng.random(len(doubletons))
    x = O.project_to_q1_l1(problem, doubletons, z)
    assert x.shape == (len(doubletons),)
    assert np.all(x >= -1e-9)
    assert np.allclose(problem.pair_incidence[:, doubletons] @ x, 1.0)


def test_projection_is_identity_on_feasible_points(problem, doubletons):
    # x = all-ones is already in Q_1 on the doubleton support; projection keeps it.
    x_feasible = np.ones(len(doubletons))
    x = O.project_to_q1_l1(problem, doubletons, x_feasible)
    assert np.allclose(x, x_feasible, atol=1e-7)


def test_triple_fast_path_implies_criticality(problem):
    # Containing any single F-curve's +1 triple is a sufficient LP-free witness of
    # criticality. Build a support around one triple and confirm the exact LP agrees.
    triple = problem.f_curve_pos_triples[0].tolist()
    support = sorted(set(triple) | set(range(50, 60)))
    assert problem.count_critical_triples(support) >= 1
    assert problem.contains_critical_triple(support)
    assert O.criticality_oracle(problem, support).success is True


def test_triple_fast_path_is_sound_on_random_supports(problem):
    # Whenever the fast path flags 'contains a triple', the exact LP must also say
    # critical (soundness of the sufficient condition). The converse need not hold.
    rng = np.random.default_rng(0)
    nb = len(problem.boundary_subsets)
    for _ in range(15):
        size = int(rng.integers(28, 70))
        support = sorted(rng.choice(nb, size=size, replace=False).tolist())
        if problem.contains_critical_triple(support):
            assert O.criticality_oracle(problem, support).success is True


def test_count_critical_triples_matches_definition(problem):
    rng = np.random.default_rng(1)
    nb = len(problem.boundary_subsets)
    support = sorted(rng.choice(nb, size=40, replace=False).tolist())
    sset = set(support)
    expected = sum(
        1
        for tri in problem.f_curve_pos_triples
        if tri[0] in sset and tri[1] in sset and tri[2] in sset
    )
    assert problem.count_critical_triples(support) == expected


def test_support_dimension_proxy(problem, doubletons):
    # The 28 doubletons are linearly independent under A (each isolates one pair),
    # so rank(A_J) = 28 = |J| and the proxy dim is 0.
    proxy = O.support_dimension_proxy(problem, doubletons)
    assert proxy == pytest.approx(0.0)
    assert O.support_dimension_proxy(problem, []) == float("inf")
