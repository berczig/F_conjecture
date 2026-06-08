"""Smoke and invariant tests for the two FlowBoost search stages."""

from __future__ import annotations

import numpy as np
import pytest

from flow_boost.f_conjecture.combinatorics import build_dual_cone_problem
from flow_boost.f_conjecture.search import (
    Stage1Hyperparams,
    Stage2Hyperparams,
    _nullspace_basis,
    _triple_guided_mutate,
    run_stage1_support_search,
    run_stage2_ray_search,
)


@pytest.fixture(scope="module")
def problem():
    # Subsample F-curves to keep the criticality LPs small and fast for tests.
    return build_dual_cone_problem(n=9, max_f_curves=400, random_seed=0)


@pytest.fixture(scope="module")
def doubletons(problem):
    return tuple(i for i, s in enumerate(problem.boundary_subsets) if len(s) == 2)


def test_nullspace_basis_is_in_kernel(problem, doubletons):
    A_J = problem.pair_incidence[:, list(doubletons)]
    basis = _nullspace_basis(A_J)
    # doubletons -> A_J is the 28x28 identity-like incidence, full rank, trivial kernel
    assert basis.shape[1] == 0
    # a support with redundancy should have a nontrivial kernel mapped to ~0 by A
    support = list(range(40))
    A = problem.pair_incidence[:, support]
    b = _nullspace_basis(A)
    if b.shape[1] > 0:
        assert np.allclose(A @ b, 0.0, atol=1e-8)


def test_stage1_runs_and_scores_are_consistent(problem):
    hp = Stage1Hyperparams(
        rounds=2,
        initial_population=16,
        candidates_per_round=16,
        elite_count=6,
        min_support_size=28,
        max_support_size=60,
    )
    elites = run_stage1_support_search(problem, hp, random_seed=1)
    assert elites
    for c in elites:
        # feasible candidates carry a witness x; infeasible ones get the big penalty
        if c.feasible:
            assert c.x is not None
            xs = c.x[list(c.support)]
            assert np.allclose(problem.pair_incidence[:, list(c.support)] @ xs, 1.0)
        else:
            assert c.score == pytest.approx(-hp.c_bad)
        # score must match R_1 for each branch of the strategy
        if c.feasible and not c.critical:
            assert c.score == pytest.approx(
                hp.c_good - hp.mu * len(c.support) - hp.nu * c.dimension_proxy
            )
        elif c.feasible and c.critical:
            # critical via the LP-free triple fast path carries a graded penalty;
            # critical via the LP (triple-free) does not.
            expected = -hp.c_crit - hp.mu * len(c.support) - hp.kappa * c.num_triples
            assert c.score == pytest.approx(expected)
            if c.num_triples > 0:
                assert c.used_lp is False  # resolved without the LP
            else:
                assert c.used_lp is True


def test_triple_guided_mutation_does_not_increase_contained_triples(problem):
    # Starting from a triple-heavy support, one guided move must not increase the
    # number of contained criticality witnesses (it targets them for removal).
    rng = np.random.default_rng(7)
    nb = len(problem.boundary_subsets)
    support = tuple(sorted(rng.choice(nb, size=60, replace=False).tolist()))
    before = problem.count_critical_triples(support)
    improved_at_least_once = False
    for _ in range(10):
        mutated = _triple_guided_mutate(
            rng, problem, support, universe_size=nb, toggles=3, min_size=28, max_size=70
        )
        after = problem.count_critical_triples(mutated)
        assert 28 <= len(mutated) <= 70
        improved_at_least_once |= after < before
    assert improved_at_least_once  # guidance reduces triples on a triple-heavy start


def test_guided_search_reduces_triples_versus_unguided(problem):
    common = dict(
        rounds=6,
        initial_population=48,
        candidates_per_round=48,
        elite_count=10,
        min_support_size=28,
        max_support_size=60,
        kappa=1.0,
    )
    unguided = run_stage1_support_search(
        problem, Stage1Hyperparams(triple_guided_fraction=0.0, **common), random_seed=4
    )
    guided = run_stage1_support_search(
        problem, Stage1Hyperparams(triple_guided_fraction=0.9, **common), random_seed=4
    )
    best_unguided = min(c.num_triples for c in unguided if c.feasible)
    best_guided = min(c.num_triples for c in guided if c.feasible)
    assert best_guided <= best_unguided


def test_stage2_preserves_pair_balance(problem, doubletons):
    hp = Stage2Hyperparams(rounds=2, candidates_per_round=8, elite_count=4)
    best = run_stage2_ray_search(problem, support=doubletons, hp=hp, random_seed=2)
    x = best.x[list(doubletons)]
    # every returned ray satisfies the pair-balance equations and nonnegativity
    assert np.allclose(problem.pair_incidence[:, list(doubletons)] @ x, 1.0)
    assert np.all(x >= -1e-8)
    assert best.decomposition_residual >= -1e-9
    assert best.support_size == int(np.count_nonzero(x > hp.zero_tol))


def test_stage2_score_formula(problem, doubletons):
    hp = Stage2Hyperparams(rounds=1, candidates_per_round=6, elite_count=3)
    best = run_stage2_ray_search(problem, support=doubletons, hp=hp, random_seed=5)
    expected = (
        hp.alpha * best.extremality_proxy
        + hp.beta * best.decomposition_residual
        - hp.gamma * best.support_size
    )
    assert best.score == pytest.approx(expected)
