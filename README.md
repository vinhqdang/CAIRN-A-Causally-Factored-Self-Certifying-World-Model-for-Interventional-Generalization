# CAIRN: A Causally-Factored, Self-Certifying World Model for Interventional Generalization

**CAIRN** (**C**ausal **A**ction-conditioned **I**nterventional **R**ollout
**N**etwork) is a world-model architecture and training algorithm in which
(i) latent dynamics are factored over a learned sparse causal graph,
(ii) actions and external shocks enter as *interventions on specific
mechanisms* (Pearl graph surgery, implemented architecturally), and
(iii) every mechanism carries an internal betting martingale — the
**e-gate** — so the model knows, with anytime-valid statistical evidence,
which parts of itself are currently wrong, enabling mechanism-level
adaptation instead of whole-model failure under distribution shift.

The full specification, motivation, related work, theory targets, and paper
plan are in [`algorithm.md`](algorithm.md).  This repository implements the
algorithm and its evaluation on synthetic networks, on recordings from a
physical wind tunnel (Causal Chambers, CC BY 4.0), and on HalfCheetah with
silent actuator faults.  `algorithm.md` is the original plan; where it differs
from `paper/main.tex`, the paper is current.

## Repository layout

```
cairn/
  quantile.py       Quantile machinery: monotone heads, pinball loss, PIT,
                    inverse-CDF sampling, conformal PIT recalibration
  structure.py      Learned adjacency A and action-target mask M
                    (Gumbel-sigmoid, straight-through; DBN => no acyclicity
                    constraint needed)
  mechanisms.py     Per-node quantile-headed mechanism MLPs and the
                    evidence-weighted mechanism libraries
  egate.py          The e-gate: ONS-adapted betting e-processes over PIT
                    validity (location + dispersion bets), Ville alarms
  model.py          CairnWorldModel: factored transition kernel, do-surgery,
                    quantile-propagated rollouts with evidence-driven
                    uncertainty inflation, deployment monitoring
  losses.py         Training objective: pinball + sparsity + interventional
                    consistency + sparse-mechanism-shift invariance +
                    differentiable rollout-calibration penalty
  train.py          Two-timescale training (fast mechanisms, slow structure)
  adapt.py          Deployment loop: evidence-triggered localized mechanism
                    refits, online structure repair, sliding-holdout
                    PIT maintenance
  planner.py        CEM planning with CVaR over quantile rollouts
  baselines.py      Monolithic WM, PETS-style ensemble, global e-gate
                    ablation, two-sided CUSUM detector
  temporal.py       Model with several lags and within-step edges
  representation.py Recovery of unknown state variables from innovations
  tolerance.py      Exact payoff tolerance and its choice on nominal data
  nominal_band.py   Per-mechanism null calibrated on whole nominal episodes
  diagnosis.py      Which learned edge broke, confidence set, closed-form repair
  egate_mixture.py  Age-mixture gate with a centre and tolerance per mechanism
  monitor.py        Mixture-over-starts gates on learned mechanisms
  discovery.py      Causal-discovery baselines
  stable_rca.py     Offline root-cause baseline
  envs/synthetic_dbn.py   Ground-truth nonlinear DBN with scriptable sparse
                          mechanism shifts and do-interventions
experiments/
  run_all.py        RQ1-RQ6 evaluation suite (writes results/*.json)
  make_tables.py    Regenerates RESULTS.md from the result JSONs
  causal_discovery.py, unknown_variables.py, wind_tunnel.py, halfcheetah.py,
  offline_rca.py, tolerance.py, edge_faults.py, motor_faults.py   Experiments of the other sections
  wind_graph.py     Learned wind-tunnel graph against the published one
  author_code.py    Loads baselines from their authors' repositories
  make_new_tables.py  Writes paper/tables/ for these experiments
  common.py         Shared setup: model zoo, deployment refits, calibration
tests/              Unit tests (e-gate validity & power, surgery semantics,
                    PIT uniformity, training smoke, adaptation smoke)
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests -q                 # unit tests
python experiments/run_all.py --smoke     # fast end-to-end check (~2 min)
python experiments/run_all.py             # full suite (CPU, ~1.5 h)
python experiments/make_tables.py         # regenerate RESULTS.md
```

The other experiments take a seed and write one JSON each into `results/`:

```bash
python experiments/wind_tunnel.py --src multi --seed 0     # also --src single; seeds 0-2
python experiments/halfcheetah.py --seed 1 --steps 2500    # seeds 1-5
python experiments/edge_faults.py --kind even --seed 0     # also monotone, interaction; seeds 10-19 in the paper
python experiments/motor_faults.py --graph learned --seed 0   # also known; seeds 10-19 in the paper
python experiments/structure_ablation.py --seed 6 --steps 2500   # seeds 1-10
python experiments/wind_structure.py --src multi --seed 0   # also single; seeds 0-2
python experiments/offline_rca.py --data halfcheetah --seed 1
python experiments/wind_graph.py --src multi --seed 0      # also --src single; seeds 0-2
python experiments/unknown_variables.py --noise laplace --seed 10   # seeds 10-19
python experiments/make_new_tables.py
```

`wind_structure.py` reuses the models trained by `wind_tunnel.py`: set `CAIRN_CACHE`
to a directory for both. The other scripts use that directory if it is set.

Some baselines run on their authors' code, which is not redistributed here.
The docstring of `experiments/author_code.py` lists the repositories; clone
them into one directory and set `CAIRN_EXTERNAL` to it.  Tests that need them
are skipped when they are missing.

The first-order benchmark is reported in [`RESULTS.md`](RESULTS.md), regenerated only via
`make_tables.py` from the JSONs in `results/`.

## What the experiments show (see RESULTS.md for numbers)

- **RQ1 Interventional generalization**: rollout error under held-out
  do-interventions, with the structural descendant/non-descendant split.
- **RQ2 Detection & localization**: anytime-valid per-mechanism alarms vs
  tuned CUSUM, ensemble disagreement, and an unlocalized global
  e-gate; includes an exact-null verification of the Ville guarantee.
- **RQ3 Adaptation speed**: e-gate-triggered localized mechanism refits vs
  full fine-tuning at a matched gradient budget.
- **RQ4 Calibration**: horizon-resolved rollout interval coverage
  in-distribution, under shift (with and without evidence-driven
  uncertainty inflation), and after adaptation.
- **RQ5 Planning**: CVaR-CEM control before/after mechanism shifts.
- **RQ6 Structure recovery**: SHD/F1 of the learned graph and action-target
  mask vs regime diversity.
