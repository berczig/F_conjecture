# F_conjecture

FlowBoost-based dual-cone search for the strong F-conjecture on $\overline{M}_{0,9}$.

This repository now contains an executable implementation of the strategy described in `f_conjecture_dual_trategy.tex`:

1. Stage 1 searches over supports $J \subset \mathcal{B}$.
2. Stage 1 exact LP oracles keep only supports that are:
	 - feasible for normalized effective PBDs ($Q_1(J)$ nonempty), and
	 - noncritical (via Mellit-Fedorchuk criticality LP).
3. Stage 2 searches inside selected supports for rays $x \in Q_1(J)$ that are:
	 - sparse / extremal-looking, and
	 - hard to decompose into nonnegative sums of F-curves.
4. Every score is driven by exact LP computations (not by heuristic-only checks).

## What Was Built

### 1) Robust package initialization

- Updated `flow_boost/__init__.py` so importing `flow_boost` no longer crashes when `config.cfg` is missing.
- Added optional environment override via `FLOW_BOOST_CONFIG`.
- Added default `config.cfg` in repo root.

### 2) New F-conjecture dual-cone module

New package: `flow_boost/f_conjecture/`

- `combinatorics.py`
	- Builds reduced boundary coordinates $\mathcal{B} = \{S \subset [8] : 2 \le |S| \le 7\}$ (246 coordinates).
	- Builds pair set $\mathcal{P}$ (28 constraints).
	- Builds pair-incidence matrix $A \in \{0,1\}^{28 \times 246}$.
	- Generates all unlabeled 4-partitions of $[9]$ (7770 F-curves in the full run).
	- Builds reduced F-curve intersection matrix $M \in \mathbb{Z}^{246 \times 7770}$.

- `oracles.py`
	- `support_feasibility_oracle`: LP for $Ax=\mathbf{1}$, $x\ge0$ on support $J$.
	- `criticality_oracle`: LP for support criticality test.
	- `decomposition_residual_oracle`: LP for
		$$\delta_F(x)=\min_{\lambda\ge0}\|M\lambda-x\|_1.$$
	- `project_to_q1_l1`: projection surrogate back to feasible slice $Q_1(J)$.
	- `support_dimension_proxy`: uses $|J|-\operatorname{rank}(A_J)$.

- `search.py`
	- Stage 1 support-search loop (FlowBoost-style: generate -> score -> mutate -> keep elites).
	- Stage 2 ray-search loop with trade moves in approximately $\ker(A_J)$ and projection back to $Q_1(J)$.
	- Supports score components aligned with the note:
		- support feasibility,
		- noncriticality (graded, see below),
		- sparsity,
		- extremality proxy,
		- decomposition residual.

### Criticality fast path and triple-guided search

If a support $J$ fully contains the three $+1$ coordinates of **any single** F-curve
column, that column is already $\le 0$ outside $J$, so $J$ is **critical** — no LP
needed. This is exposed as `DualConeProblem.count_critical_triples` /
`contains_critical_triple`.

Consequences, all measured on the full 7770-F-curve problem:

- **Speed.** The triple check is ~5000x faster than the 7770-variable criticality
  LP, and resolves essentially every support the search meets (200/200 random
  supports of size 28–90 contain a triple). The exact `criticality_oracle` now only
  runs for the rare *triple-free* candidates. A full Stage-1 round that was
  LP-bound now runs in well under a second.
- **Gradient.** `R_1` adds a graded penalty $-\kappa \cdot (\#\text{contained triples})$,
  turning the previously flat critical region into a slope toward triple-free
  (hence possibly noncritical) supports.
- **Guided local search.** `_triple_guided_mutate` removes the coordinates that
  participate in the most contained triples. With `triple_guided_fraction=0.85`
  the best contained-triple count among elites drops from ~27 (unguided) to **0**,
  i.e. the search reliably reaches triple-free *feasible* supports, where the exact
  LP then certifies criticality.

> Empirical note for $n=9$: every feasible support found so far — including the
> sparsest ($Q_1$ vertices, size 13–28) and the triple-free ones the guided search
> reaches — is still **critical** (via F-curve *combinations*, caught by the exact
> LP). A single F-curve's triple is only a *sufficient* criticality witness; a zero
> triple count is necessary but not sufficient for noncriticality. This is
> consistent with the dual strong F-conjecture holding on $\overline{M}_{0,9}$,
> though it is not a proof: the value of the search is to drive candidates to the
> triple-free frontier cheaply so the exact LP only has to certify the survivors.

- `pipeline.py`
	- End-to-end CLI pipeline:
		1. build dual-cone data,
		2. run Stage 1 support search,
		3. run Stage 2 ray search on top supports,
		4. save best ray and run summary artifacts.

- `__init__.py`
	- Exports the new API for direct import usage.

### 3) Dependency and tooling updates

- Added `requirements.txt` with the required packages.
- Updated `flow_boost/package_reader.py` to remove hardcoded absolute paths and make it repo-portable.

## File Map (New Pieces)

- `flow_boost/f_conjecture/__init__.py`
- `flow_boost/f_conjecture/combinatorics.py`
- `flow_boost/f_conjecture/oracles.py`
- `flow_boost/f_conjecture/search.py`
- `flow_boost/f_conjecture/pipeline.py`
- `config.cfg`
- `requirements.txt`

## Installation

```bash
pip install -r requirements.txt
```

## Run The F-conjecture Pipeline

From repository root:

```bash
python -m flow_boost.f_conjecture.pipeline
```

Useful options:

```bash
python -m flow_boost.f_conjecture.pipeline \
	--seed 7 \
	--stage1-rounds 10 \
	--stage1-population 128 \
	--stage2-rounds 16 \
	--stage2-supports 5 \
	--output-dir flow_boost/output/f_conjecture
```

For faster exploratory runs (uses a random subset of F-curves instead of all 7770):

```bash
python -m flow_boost.f_conjecture.pipeline --max-f-curves 1500
```

For full-exact LP search (no F-curve subsampling), do not set `--max-f-curves`.

## Outputs

Each run writes to `flow_boost/output/f_conjecture/`:

- `summary_<timestamp>.json`
	- full run metadata,
	- hyperparameters,
	- top stage-1 supports,
	- best stage-2 ray statistics.

- `best_ray_<timestamp>.npy`
	- best found reduced ray vector $x \in \mathbb{R}^{246}$.

## Tests

Exact-arithmetic and invariant tests live in `flow_boost/f_conjecture/tests/`:

```bash
python -m pytest flow_boost/f_conjecture/tests/ -q
```

They verify, among other things, that:

- the discrete data matches the closed forms in the note ($|\mathcal{B}|=246$, $|\mathcal{P}|=28$, $S(9,4)=7770$);
- the F-curve matrix $M$ equals an independent from-scratch intersection computation in full $[9]$ coordinates (all 7770 columns), and is $S_8$-equivariant;
- each LP oracle (feasibility, criticality, decomposition residual, projection) behaves correctly on known supports/points;
- both search stages preserve pair-balance ($Ax=\mathbf 1$, $x\ge 0$) and report scores consistent with $R_1$ and $R_2$.

> Note: a positive decomposition residual $\delta_F(x)>0$ is only a counterexample
> witness when the **full** F-curve set is used (no `--max-f-curves`). Subsampling
> shrinks the cone $P$ and produces false positives; the pipeline flags this via
> `decomposition_is_certifiable` in the run summary.

## Strategy Mapping To The TeX Note

The implemented code follows the note section-by-section:

- Reduced coordinates and incidence matrix $A$: implemented in `combinatorics.py`.
- F-curve intersection matrix $M$: implemented in `combinatorics.py`.
- Stage 1 LP checks (feasibility + criticality): implemented in `oracles.py` and used by `search.py`.
- Stage 1 score terms $R_1(J)$: encoded in `search.py`.
- Stage 2 projection and trade-based local search: implemented in `oracles.py` and `search.py`.
- Stage 2 decomposition residual and extremality proxy: implemented in `oracles.py` and `search.py`.
- Full closed loop (generate, score, improve, repeat): implemented in `pipeline.py`.

## Notes On Existing FlowBoost Modules

The repository also contains general FlowBoost components for geometric optimization tasks (sphere packing, Heilbronn, star discrepancy, Tammes, circles in square). The new F-conjecture dual-cone code is intentionally isolated under `flow_boost/f_conjecture/` so it can be developed independently while still sharing the package namespace.

