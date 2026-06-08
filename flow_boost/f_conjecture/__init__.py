"""FlowBoost dual-cone tooling for the strong F-conjecture on Mbar_0,9."""

from .combinatorics import DualConeProblem, build_dual_cone_problem
from .oracles import (
    LPStatus,
    criticality_oracle,
    decomposition_residual_oracle,
    support_feasibility_oracle,
)
from .search import (
    Stage1Candidate,
    Stage1Hyperparams,
    Stage2Candidate,
    Stage2Hyperparams,
    run_stage1_support_search,
    run_stage2_ray_search,
)

__all__ = [
    "DualConeProblem",
    "LPStatus",
    "Stage1Candidate",
    "Stage1Hyperparams",
    "Stage2Candidate",
    "Stage2Hyperparams",
    "build_dual_cone_problem",
    "criticality_oracle",
    "decomposition_residual_oracle",
    "support_feasibility_oracle",
    "run_stage1_support_search",
    "run_stage2_ray_search",
]
