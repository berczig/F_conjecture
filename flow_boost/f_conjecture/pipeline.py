from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .combinatorics import build_dual_cone_problem
from .search import (
    Stage1Candidate,
    Stage1Hyperparams,
    Stage2Hyperparams,
    run_stage1_support_search,
    run_stage2_ray_search,
)


def _candidate_to_json(candidate: Stage1Candidate) -> dict:
    return {
        "support_size": len(candidate.support),
        "support_indices": list(candidate.support),
        "score": float(candidate.score),
        "feasible": bool(candidate.feasible),
        "critical": bool(candidate.critical),
        "num_critical_triples": int(candidate.num_triples),
        "criticality_checked_by_lp": bool(candidate.used_lp),
        "dimension_proxy": float(candidate.dimension_proxy),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FlowBoost dual-cone pipeline for the strong F-conjecture on Mbar_0,9.",
    )

    parser.add_argument("--n", type=int, default=9, help="Moduli index n in Mbar_0,n (default: 9).")
    parser.add_argument(
        "--distinguished",
        type=int,
        default=9,
        help="Distinguished label used for reduced boundary coordinates (default: 9).",
    )
    parser.add_argument(
        "--max-f-curves",
        type=int,
        default=None,
        help="Optional cap on number of F-curves used in LPs for faster exploratory runs.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed.")

    parser.add_argument("--stage1-rounds", type=int, default=8)
    parser.add_argument("--stage1-population", type=int, default=96)
    parser.add_argument("--stage1-elites", type=int, default=16)
    parser.add_argument("--stage1-min-support", type=int, default=32)
    parser.add_argument("--stage1-max-support", type=int, default=90)
    parser.add_argument("--stage1-mutation-toggles", type=int, default=3)
    parser.add_argument(
        "--stage1-kappa",
        type=float,
        default=1.0,
        help="Weight on the contained-F-curve-triple penalty in the Stage-1 score.",
    )
    parser.add_argument(
        "--stage1-triple-guided-fraction",
        type=float,
        default=0.5,
        help="Fraction of Stage-1 mutations that use the triple-guided move (0 disables it).",
    )

    parser.add_argument("--stage2-rounds", type=int, default=12)
    parser.add_argument("--stage2-candidates", type=int, default=24)
    parser.add_argument("--stage2-elites", type=int, default=8)
    parser.add_argument("--stage2-supports", type=int, default=3, help="How many stage-1 supports to refine in stage-2.")
    parser.add_argument("--trade-step", type=float, default=0.15)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("flow_boost/output/f_conjecture"),
        help="Directory where run artifacts are stored.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    problem = build_dual_cone_problem(
        n=args.n,
        distinguished=args.distinguished,
        include_f_curves=True,
        max_f_curves=args.max_f_curves,
        random_seed=args.seed,
    )

    stage1_hp = Stage1Hyperparams(
        rounds=args.stage1_rounds,
        initial_population=args.stage1_population,
        candidates_per_round=args.stage1_population,
        elite_count=args.stage1_elites,
        min_support_size=args.stage1_min_support,
        max_support_size=args.stage1_max_support,
        mutation_toggles=args.stage1_mutation_toggles,
        kappa=args.stage1_kappa,
        triple_guided_fraction=args.stage1_triple_guided_fraction,
    )

    stage2_hp = Stage2Hyperparams(
        rounds=args.stage2_rounds,
        candidates_per_round=args.stage2_candidates,
        elite_count=args.stage2_elites,
        trade_step=args.trade_step,
    )

    stage1_candidates = run_stage1_support_search(problem=problem, hp=stage1_hp, random_seed=args.seed)
    if not stage1_candidates:
        raise RuntimeError("Stage-1 did not produce candidates.")

    refinable = [candidate for candidate in stage1_candidates if candidate.feasible and candidate.x is not None]
    if not refinable:
        raise RuntimeError("Stage-1 produced no feasible supports for stage-2 refinement.")

    # The strategy (Sec. "Stage 2") requires conditioning on feasible *noncritical*
    # supports. Prefer those; only fall back to critical supports (with a warning)
    # when Stage 1 found no feasible noncritical support this run.
    noncritical_refinable = [c for c in refinable if not c.critical]
    if noncritical_refinable:
        refined_noncritical = True
        to_refine = noncritical_refinable[: max(1, args.stage2_supports)]
    else:
        refined_noncritical = False
        print(
            "[FlowBoost-F] WARNING: no feasible noncritical support found in Stage 1; "
            "refining critical supports as a fallback. Per the strategy these are not "
            "expected to host new extremal obstructions."
        )
        to_refine = refinable[: max(1, args.stage2_supports)]

    stage2_results = []
    for i, candidate in enumerate(to_refine):
        best_ray = run_stage2_ray_search(
            problem=problem,
            support=candidate.support,
            hp=stage2_hp,
            random_seed=args.seed + i + 1,
            initial_full_x=candidate.x,
        )
        stage2_results.append(best_ray)

    stage2_results.sort(key=lambda c: c.score, reverse=True)
    best = stage2_results[0]

    now_utc = datetime.now(timezone.utc)
    stamp = now_utc.strftime("%Y%m%d_%H%M%S")
    x_path = output_dir / f"best_ray_{stamp}.npy"
    np.save(x_path, best.x)

    # A nonzero decomposition residual only witnesses a candidate counterexample when
    # the FULL F-curve set is used. With --max-f-curves the cone P is artificially
    # shrunk, so delta_F(x) > 0 is expected and is NOT a certificate.
    used_full_f_curves = args.max_f_curves is None
    if best.decomposition_residual > 1e-6:
        if used_full_f_curves:
            print(
                "[FlowBoost-F] NOTE: best ray has delta_F > 0 against the full F-curve set; "
                "verify in exact rational arithmetic before claiming a counterexample."
            )
        else:
            print(
                "[FlowBoost-F] NOTE: delta_F > 0 but --max-f-curves subsamples the F-curve "
                "cone; this is NOT a certificate. Re-run without --max-f-curves to check."
            )

    metadata = {
        "timestamp_utc": now_utc.isoformat(),
        "problem": {
            "n": problem.n,
            "distinguished": problem.distinguished,
            "num_boundary_subsets": len(problem.boundary_subsets),
            "num_pairs": len(problem.pairs),
            "num_f_curves": 0 if problem.f_curve_matrix is None else int(problem.f_curve_matrix.shape[1]),
            "used_full_f_curves": used_full_f_curves,
        },
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "stage1_hyperparams": asdict(stage1_hp),
        "stage2_hyperparams": asdict(stage2_hp),
        "stage1_top": [_candidate_to_json(c) for c in stage1_candidates[:10]],
        "stage2_refined_noncritical_supports": refined_noncritical,
        "best_stage2": {
            "score": float(best.score),
            "decomposition_residual": float(best.decomposition_residual),
            "decomposition_is_certifiable": used_full_f_curves,
            "extremality_proxy": float(best.extremality_proxy),
            "support_size": int(best.support_size),
            "support_indices": list(best.support),
            "best_ray_path": str(x_path),
        },
    }

    summary_path = output_dir / f"summary_{stamp}.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("[FlowBoost-F] Run complete")
    print(f"[FlowBoost-F] Summary: {summary_path}")
    print(f"[FlowBoost-F] Best ray: {x_path}")


if __name__ == "__main__":
    main()
