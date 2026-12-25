# Test Rerun Scheduling: Artifact and Reproduction Guide

This repository contains the implementation, datasets, frozen execution records, and reproduction scripts for budgeted sequential test rerun scheduling.

All numerical analyses run offline from the bundled records and replay inputs without internet access, a GPU, LaTeX, CARLA, or external project checkouts. Original benchmark releases and authors are credited in [SOURCES.md](SOURCES.md).

## Directory Structure

- `code/`: Core scheduler implementations (`probe_full_engine.py`, `probe_small_engine.py`), replay drivers (`driving.py`, `fixed.py`, `scale.py`, `cases.py`, `live_analysis.py`), and verification utilities.
- `extra/`: Component analysis, held-out validation, live online session auditing (`audit_online.py`), overhead measurement (`overhead.py`), and figure generation (`plots.py`, `tables.py`).
- `data/`: Benchmark inputs for Amini-TransFuser, CANNIER (`data/pools/*.npz`, `items.csv`, `links.csv`), SensoDat (`sensodat_fresh.npz`), and live subprocess manifests (`actions.csv`).
- `records/`, `runs/`, `tables/`: Frozen replay traces, subprocess timings, and summary CSVs.
- `paper/`: Reference LaTeX table inputs checked against regenerated outputs.
- `fresh/`: Optional live subprocess collection procedure on Loguru and Graphene (see [fresh/README.md](fresh/README.md)).
- `SHA256SUMS`: Integrity manifest for all bundled files.

## 1. Quick Offline Verification

Run with Python 3.12 (standard library only, with assertions enabled):

```sh
python verify.py
```

This checks the `SHA256SUMS` manifest, verifies the raw-to-canonical mapping of the 500 Amini route records and the motivating cost example, recomputes headline means and leave-one-route-out comparisons, validates the 840 subprocess traces, and checks the online sessions. Outputs are written to `generated/`, ending with `All quick checks passed.`

## 2. Recompute Statistics, Tables, and Figures

Install the Python dependencies in `requirements.txt` (Python 3.12):

```sh
python -m pip install -r requirements.txt
python verify_counts.py
python rebuild.py
python -B extra/tables.py
python -B extra/plots.py
python -B extra/overhead.py
python -B extra/c0_sensitivity.py
python -B extra/audit_online.py
```

- `verify_counts.py`: Verifies 458 finite-replay summaries, 108 paired comparisons with percentile bootstrap intervals, attainment times, and archive consistency.
- `rebuild.py`: Regenerates the LaTeX tables (`counts.tex`, `routes.tex`, `summary.tex`, `sensitivity.tex`, and supplementary tables) and Figures 2–3 under `generated/`, checking exact agreement with `paper/`.
- `extra/plots.py`: Generates Figure 4 (`component-confirmed.pdf`, `component-heldout.pdf`) and Figure 5 (`context-cost.pdf`) from frozen records.
- `extra/overhead.py`: Computes online scheduling gaps from `records/online` and benchmarks single-index boundary evaluations (`generated/extra/overhead.csv`).
- `extra/c0_sensitivity.py`: Evaluates robustness to misspecified (`0.5x`, `2.0x`) and pilot-sampled initial cost estimates $c_0$ on Amini and CANNIER (`generated/extra/c0_sensitivity.csv`).
- `extra/audit_online.py`: Replays and verifies every priority, confirmation, and deadline decision in the 24 live Loguru sessions.

### Additional Mechanism and Control Checks

Run sequentially from the repository root:

```sh
python -B extra/check_title.py
python -B extra/check_evidence.py
python -B extra/check_premium.py
python -B extra/check_simple.py
python -B extra/check_python.py
python -B extra/mechanism.py
python -B extra/compare.py
```

These scripts verify prefix comparisons (`extra/pairs.csv`), on-policy decision counts (`extra/on_policy.csv`), finite-sample power, cost-premium bounds, and the 28,800 component/panel schedules in `extra/component.csv` and `extra/panel.csv`.

## 3. Full Policy Replay

To rerun all four benchmark replay groups from source inputs and compare against frozen records:

```sh
python replay.py
```

Individual groups can be run separately:

| Command | Scope |
|---|---|
| `python replay.py routes` | Amini route schedules, normalization, milestone checks, simple baselines, and 36 leave-one-route-out checks |
| `python replay.py live` | Subprocess trace validation and 14,976 measured-cost schedules on Loguru and Graphene |
| `python replay.py python` | Local CANNIER rate tables, eligibility controls, setup-cost surcharges, and ordinary-order marginals across 30 projects |
| `python replay.py scale` | Refit 10 SensoDat predictors and replay 1,080 fixed-outcome runs |
| `python replay.py --compare` | Verify an existing `generated/` output set without recomputation |

Replays use up to four worker processes and create a local rate cache (~143 MiB) under `generated/`.

## Artifact-to-Paper Map

| Paper Element | Primary Inputs and Script |
|---|---|
| Motivating example (Section 3) | `records/routes/route33_costs.csv`, `records/routes/first33.csv`, `code/cost_check.py` |
| Table 2 and Figure 2 (RQ1) | `runs/full_runs.csv`, `runs/cases_runs.csv`, `runs/sensodat_runs.csv`, `tables/contrasts.csv`, `rebuild.py` |
| Table 3 (Amini matched streams) | `records/routes/review_runs.csv`, `records/routes/review_summary.csv`, `rebuild.py` |
| Figure 3 and Table 4 (RQ2) | `time_accounting.csv`, `tables/summary.csv`, `runs/probe_summary.csv`, `rebuild.py` |
| Figure 4 (Component & held-out 5-of-5) | `extra/component.csv`, `extra/panel.csv`, `extra/plots.py` |
| Figure 5 (Context & setup cost, RQ3) | `records/prices/parts/`, `extra/plots.py` |
| Live overhead & microbenchmarks (RQ3, Section 6) | `records/online/`, `extra/audit_online.py`, `extra/overhead.py` |
| Table 5 (Sensitivity & rules, RQ4) | `runs/full_runs.csv`, `runs/cases_runs.csv`, `rebuild.py` |

## Measurement Conventions

- Matched Amini comparisons use 32 common tie-breaking streams (seeds 20–51) across 12 within-route permutations (seeds 2000–2011).
- Bootstrap 95% confidence intervals use 10,000 paired percentile resamples (seed 20261220) over 12 orders, 30 projects, or 10 fits.
- Amini costs are relative (mean-normalized to 1 cost unit); see [SOURCES.md](SOURCES.md) for dataset provenance and column conventions.
- Default confirmation parameters are $\tau = 0.30$, $\delta = 0.05$, and planning quantile $\rho = 0.95$.
