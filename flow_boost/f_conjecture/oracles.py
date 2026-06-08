from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .combinatorics import DualConeProblem

try:
    from scipy.optimize import linprog
except Exception as exc:  # pragma: no cover - runtime import guard
    linprog = None
    _SCIPY_IMPORT_ERROR = exc
else:
    _SCIPY_IMPORT_ERROR = None


def _require_linprog() -> None:
    if linprog is None:
        raise ImportError(
            "scipy is required for LP oracles. Install dependencies with `pip install -r requirements.txt`."
        ) from _SCIPY_IMPORT_ERROR


@dataclass
class LPStatus:
    success: bool
    status_code: int
    message: str
    objective: float | None = None
    solution: np.ndarray | None = None


def support_feasibility_oracle(problem: DualConeProblem, support_indices: Sequence[int]) -> LPStatus:
    """Check whether the support carries a feasible normalized effective PBD in Q_1."""
    _require_linprog()

    support = sorted(set(int(i) for i in support_indices))
    if not support:
        return LPStatus(success=False, status_code=-1, message="Empty support is infeasible.")

    A_eq = problem.pair_incidence[:, support]
    b_eq = np.ones(A_eq.shape[0], dtype=float)
    c = np.zeros(len(support), dtype=float)

    res = linprog(c=c, A_eq=A_eq, b_eq=b_eq, bounds=[(0.0, None)] * len(support), method="highs")
    if not res.success:
        return LPStatus(success=False, status_code=int(res.status), message=str(res.message))

    full_x = np.zeros(problem.pair_incidence.shape[1], dtype=float)
    full_x[support] = res.x
    return LPStatus(
        success=True,
        status_code=int(res.status),
        message=str(res.message),
        objective=float(res.fun) if res.fun is not None else 0.0,
        solution=full_x,
    )


def criticality_oracle(problem: DualConeProblem, support_indices: Sequence[int]) -> LPStatus:
    """Check support criticality via the Mellit-Fedorchuk LP."""
    _require_linprog()

    if problem.f_curve_matrix is None:
        raise ValueError("criticality_oracle requires problem.f_curve_matrix.")

    support = set(int(i) for i in support_indices)
    outside = [i for i in range(len(problem.boundary_subsets)) if i not in support]

    num_f_curves = problem.f_curve_matrix.shape[1]
    c = np.zeros(num_f_curves, dtype=float)
    A_eq = np.ones((1, num_f_curves), dtype=float)
    b_eq = np.array([1.0], dtype=float)

    A_ub = None
    b_ub = None
    if outside:
        A_ub = problem.f_curve_matrix[outside, :].astype(float)
        b_ub = np.zeros(len(outside), dtype=float)

    res = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=[(0.0, None)] * num_f_curves,
        method="highs",
    )

    return LPStatus(
        success=bool(res.success),
        status_code=int(res.status),
        message=str(res.message),
        objective=float(res.fun) if (res.success and res.fun is not None) else None,
        solution=np.asarray(res.x, dtype=float) if res.success else None,
    )


def decomposition_residual_oracle(problem: DualConeProblem, x: np.ndarray) -> LPStatus:
    """Compute delta_F(x) = min_{lambda>=0} ||M lambda - x||_1 as an LP."""
    _require_linprog()

    if problem.f_curve_matrix is None:
        raise ValueError("decomposition_residual_oracle requires problem.f_curve_matrix.")

    x = np.asarray(x, dtype=float)
    M = problem.f_curve_matrix.astype(float)

    if x.shape != (M.shape[0],):
        raise ValueError(f"x must have shape {(M.shape[0],)}, got {x.shape}.")

    n_b, n_f = M.shape
    I = np.eye(n_b, dtype=float)

    A_ub_top = np.hstack([M, -I])
    A_ub_bottom = np.hstack([-M, -I])
    A_ub = np.vstack([A_ub_top, A_ub_bottom])
    b_ub = np.concatenate([x, -x])

    c = np.concatenate([np.zeros(n_f, dtype=float), np.ones(n_b, dtype=float)])
    bounds = [(0.0, None)] * (n_f + n_b)

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return LPStatus(success=False, status_code=int(res.status), message=str(res.message))

    return LPStatus(
        success=True,
        status_code=int(res.status),
        message=str(res.message),
        objective=float(res.fun),
        solution=np.asarray(res.x, dtype=float),
    )


def project_to_q1_l1(problem: DualConeProblem, support_indices: Sequence[int], z_support: np.ndarray) -> np.ndarray:
    """Project onto Q_1(support) using an L1 surrogate projection LP."""
    _require_linprog()

    support = sorted(set(int(i) for i in support_indices))
    if not support:
        raise ValueError("support_indices must be non-empty.")

    z = np.asarray(z_support, dtype=float)
    if z.shape != (len(support),):
        raise ValueError(f"z_support must have shape {(len(support),)}, got {z.shape}.")

    A_eq_x = problem.pair_incidence[:, support].astype(float)
    num_x = len(support)
    num_t = len(support)

    I = np.eye(num_x, dtype=float)
    A_ub_top = np.hstack([I, -I])
    A_ub_bottom = np.hstack([-I, -I])
    A_ub = np.vstack([A_ub_top, A_ub_bottom])
    b_ub = np.concatenate([z, -z])

    A_eq = np.hstack([A_eq_x, np.zeros((A_eq_x.shape[0], num_t), dtype=float)])
    b_eq = np.ones(A_eq_x.shape[0], dtype=float)

    c = np.concatenate([np.zeros(num_x, dtype=float), np.ones(num_t, dtype=float)])
    bounds = [(0.0, None)] * (num_x + num_t)

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        feasibility = support_feasibility_oracle(problem=problem, support_indices=support)
        if feasibility.success and feasibility.solution is not None:
            return feasibility.solution[support]
        raise RuntimeError(f"Projection LP failed: {res.message}")

    return np.asarray(res.x[:num_x], dtype=float)


def support_dimension_proxy(problem: DualConeProblem, support_indices: Sequence[int]) -> float:
    """Proxy for dim(Q_1(J)) via |J| - rank(A_J)."""
    support = sorted(set(int(i) for i in support_indices))
    if not support:
        return float("inf")
    A_J = problem.pair_incidence[:, support]
    return float(len(support) - np.linalg.matrix_rank(A_J))
