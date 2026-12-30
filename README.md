# CAIRN: Learning fault hypotheses from neural world models for sequential diagnosis and repair

**CAIRN** is a world model with one neural mechanism per state variable over a
learned graph, and a deployment loop built on it:

1. **Fault signatures.** Every learned edge supplies a hypothesis of how the
   prediction errors look when that edge weakens: the effect of cutting the
   input in the trained network, its first-order effect, and the input itself.
   No example of a fault is needed.
2. **Detection.** Each mechanism bets against the calibration of its own
   predictions, on the probability integral transform and along the signatures.
3. **Diagnosis.** After an alarm the edges are ranked with closed-form evidence,
   together with a confidence set.
4. **Repair.** The coefficient of the signature corrects the prediction in
   closed form; a gradient refit is compared with it on held-out samples.

This repository implements the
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
  input_gate.py     Detection with bets on the inputs
  closed_loop.py    Alarm, diagnosis, repair, and restart under repeated faults
  diagnosis_stress.py  Wrong graphs, fault strength, double faults, masking
  theory_checks.py  Simulations of the propositions
  wind_graph.py     Learned wind-tunnel graph against the published one
  author_code.py    Loads baselines from their authors' repositories
  make_new_tables.py  Writes paper/tables/ for these experiments
  make_figures_method.py, make_figures_systems.py  Write the figures of the results to paper/figures/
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
python experiments/edge_faults.py --kind even --seed 0     # also monotone, interaction; seeds 30-39 in the paper
python experiments/motor_faults.py --graph learned --seed 0   # also known; seeds 30-39 in the paper
python experiments/structure_ablation.py --seed 6 --steps 2500   # seeds 1-10
python experiments/wind_structure.py --src multi --seed 0   # also single; seeds 0-2
python experiments/diagnosis_stress.py --kind even --seed 20   # also monotone, interaction; seeds 20-29
python experiments/interaction_order.py --order 3 --seed 20   # orders 2-4; seeds 20-29
python experiments/interaction_quartic.py --order 4 --seed 20   # degree-four bets; needs the results of interaction_order.py
python experiments/stopping_learned.py --kind even --seed 20    # also monotone, interaction; seeds 20-29
python experiments/offline_rca.py --data halfcheetah --seed 1
python experiments/wind_graph.py --src multi --seed 0      # also --src single; seeds 0-2
python experiments/unknown_variables.py --noise laplace --seed 10   # seeds 10-19
python experiments/make_new_tables.py
python experiments/make_figure_summary.py
```

`wind_structure.py` reuses the models trained by `wind_tunnel.py`: set `CAIRN_CACHE`
to a directory for both. The other scripts use that directory if it is set.

Some baselines run on their authors' code, which is not redistributed here.
The docstring of `experiments/author_code.py` lists the repositories; clone
them into one directory and set `CAIRN_EXTERNAL` to it.  Tests that need them
are skipped when they are missing.

The first-order benchmark is reported in [`RESULTS.md`](RESULTS.md), regenerated only via
`make_tables.py` from the JSONs in `results/`.

## First-order benchmark (RESULTS.md)

`run_all.py` covers rollout error under interventions, detection and
localization, adaptation, calibration of rollouts, planning, and recovery of the
graph. The paper reports these results in an appendix.
