# Response to the reviews of ARTINT-D-26-01176

We thank the Associate Editor and the reviewer. Each comment is quoted and
followed by what we changed. Section names refer to the revised manuscript.

## Associate Editor

> "some assumptions are not general enough for applicability in real problems"

Three assumptions are relaxed. The state variables and their number may be
unknown (Question 1). The graph may contain several lags and within-step edges
(Weakness 2). The monitoring analysis now treats learned mechanisms and learned
graphs. The assumptions that remain are listed under "Limitations". The most
important ones are the absence of unobserved common causes and, for the
false-alarm bound, healthy episodes that resemble the calibration episodes.

> "the experimental evidence is limited to a simple synthetic problem tailored
> to demonstrate the proposed solution"

The revision adds recordings from a physical wind tunnel, a simulated robot
with actuator faults, a simulation of two coupled motors, and comparisons with
recent published methods. We ran the
authors' code where we could obtain it, and say in the paper where we could not.

## Reviewer 1

### Question 1: predefined state variables

> "Is the current method limited to settings with predefined state variables? If
> not, how does it determine the number of variables and obtain an interpretable
> variable partition when such a representation is unavailable?"

The earlier version was limited in this way. The new section "When the state
variables are not given" recovers the variables from the innovations of the
dynamics and states the conditions: a linear mixture with innovations of which
at most one is Gaussian. The number of variables comes from the spectrum of the
observations.

The variables are recovered up to order, scale, and shift. Each keeps its own
mechanism and gate, so an alarm still points to a single variable. The method
does not supply a name: what a recovered variable means has to be read from its
loadings on the sensors. Vector-valued variables are not covered.

In "Unknown state variables", eight variables are hidden behind 64-dimensional
observations. The number is found in every run. With Laplace innovations the
mean correlation with the true variables is 1.00, and shifts are localized as
well as when the true state is given (F1 0.77 against 0.76). IDOL, a recent
method for temporal representation learning, reaches 0.75 and 0.20. With
Gaussian innovations our method fails (0.82 and 0.27), as the theory predicts.
We have not tested images, and say so.

### Question 2: a real-world dataset or a standard control environment

We added both.

- **Wind tunnel (Causal Chambers).** Hidden hardware parameters change in
  recordings from a physical device. Structure is learned on one recording and
  the model is deployed on another. CAIRN reaches an F1 of 0.74 and 0.71 in the
  two directions.
- **HalfCheetah.** One of six motors silently loses torque. With nominal bands
  CAIRN reaches a mean F1 of 0.93 over ten seeds (0.89 on the first five, and 0.96 on
  five that were run after all settings had been fixed).

Both are compared with conditional conformal test martingales, WATCH, CUSUM,
ensemble disagreement (wind tunnel), StableRCA, and tsDCI. At their published
thresholds the recent sequential tests raise many false alarms. For a fair
comparison we also set their thresholds on the same nominal data as ours. On
HalfCheetah one rule, conformal calibration on whole healthy episodes, sets every
method. With one threshold each, conditional CTM and WATCH reach 0.91 and 0.93, within the
spread of our 0.89, and need 358 and 444 steps where CAIRN needs 104. We also calibrated the
other tests per mechanism. Conditional CTM, the unweighted martingale, and CUSUM then become as fast
as CAIRN, with an F1 of 0.80 to 0.85; WATCH does not (0.73 after 352 steps). On five new seeds the
picture is the same: 0.96 after 100 steps for CAIRN, 0.89 after 455 for conditional CTM with one
threshold (over all ten seeds 0.93 against 0.90, so the difference lies in speed and not in accuracy), and 0.78 to 0.85 for the three fast tests with one threshold per mechanism. If our bands are
placed inside conditional CTM, it reaches 0.95 after 98 steps and is better than our own gate. The
paper therefore presents the bands as a calibration layer for sequential tests and does not claim
that our betting scheme is superior.

A new table shows what the causal model contributes. On the robot, models that predict each
variable from the past alone reach an F1 of 0.62 to 0.64 under the same monitor, and CAIRN 0.91 to
0.96. The difference comes from the velocities of the same step as inputs of the positions, a direction that we
supply from the integration order of the simulator. When the within-step edges are learned without that
knowledge, the F1 falls to 0.71 or 0.26, and the paper reports this. Sparsity does not help, and
neither do separate networks: one shared network with these inputs reaches 0.95
and 0.94. Separate mechanisms matter for a repair that leaves the rest of the model unchanged.

In the wind tunnel scaled conditional CTM localizes slightly better than CAIRN with one
tolerance (0.77 and 0.76 against 0.74 and 0.71) and needs 1,289 and 1,095 steps where CAIRN
needs 456 and 383. A tolerance of the same kind makes conditional CTM about as fast as CAIRN. The
nominal bands work less well there, because only one healthy recording exists, and the
paper says so.

In the wind tunnel the full chain is tested: the graph is learned, the gates
raise alarms, and only the mechanisms that alarmed are refitted. On HalfCheetah
learning and monitoring are tested together, but the refit is given the name of
the faulty joint. The factored model does not predict interventions better than a
monolithic one, and we do not establish a benefit for planning. Both are stated
under "Limitations".

The earlier benchmark is now reported over three seeds in every table. This
changed some conclusions. The localized refit fails in one of three seeds when
two mechanisms shift, and more training regimes do not clearly improve the
learned graph.

### Weakness 1: no comparison with causal discovery

> "the paper does not compare its learned temporal graph with these methods"

The section "Learned graphs against causal-discovery methods" compares the graph
with PCMCI/PCMCI+, VAR-LiNGAM, DYNOTEARS, Granger lasso, neural Granger, and the
recent SC3D, a Gumbel-Sinkhorn SVAR, and transformer gradients, over ten seeds
in three settings. We measure the graph and also the localization that results
when each graph is used with the same mechanisms and gates.

CAIRN is on par with SC3D. Under Gaussian noise its mean localization is higher than
that of the other methods, but after a Holm correction only the difference to
VAR-LiNGAM is significant. With first-order dynamics nearly all methods succeed and
there is no advantage. A further experiment inserts errors into the true graph:
missing edges damage localization, while up to eight extra edges hardly do. With
the full graph, however, localization is clearly worse.

On the wind-tunnel recordings we compare the learned actuator edges with the
published graph of the device. CAIRN reports no wrong edge but misses more than a
third of them, and PCMCI has the higher F1. The paper says so.

### Weakness 2: first-order inter-slice relations only

> "excludes contemporaneous and longer-lagged effects"

The model class now has edges at any chosen number of lags and within one time
step, with an acyclicity constraint for the latter. When such edges exist,
modelling them raises the F1 of the lagged graph from 0.48 to 0.84. The gain in
localization, from 0.74 to 0.82, is not significant (p = 0.055). On HalfCheetah,
within-step edges from velocities to positions raise the share of faults for which the correct
joint ranks first from 56% to 100% with nominal bands over ten seeds. Their direction is given there
and not learned: without this knowledge the learned within-step edges make localization worse. The
evidence for learning within-step edges therefore comes from the synthetic systems, where the graph is known.

### Weakness 3: novelty of the e-gate

> "it is largely constructed from established betting e-process and calibration
> techniques"

This was fair, and we changed the algorithm in response. The gate still builds on
betting e-processes, and the paper now says which parts are known and which are
new. The new parts concern what a learned causal model makes possible.

1. *Edge diagnosis.* After an alarm, every learned edge of the affected mechanism
   becomes a fault hypothesis. Its shape is the nonlinear effect of cutting that
   edge in the network, so nobody has to list or simulate faults. The evidence has
   a closed form and comes with a confidence set. The set is valid at every sample size if the
   change rescales the learned effect of one edge and the residual scores are Gaussian. Our
   pipeline meets this only approximately, so the paper reports the coverage as an empirical
   result and gives an example in which the set fails. We also characterize which edges can be
   told apart. When influences are even functions, CAIRN ranks the faulty edge first in 87% of
   the cases after 100 samples, against 62% and 60% for methods based on linear effects. On a
   simulation of two DC motors with known parents the figures are 96%, 71%, and 69%. We also
   compare with polynomial and additive regressions. They match CAIRN from about 100 samples on
   where their basis fits, and stay behind where it does not. With a learned graph the advantage
   on the motors disappears, because the graph misses the weak nonlinear edges. On the robot no method is consistently best, and on actuator faults with
   measured wind-tunnel responses simpler regressions rank better than CAIRN. A direct search over gains on the inputs of the learned network ranks edges as well as CAIRN in
   the simulated networks and better on the wind-tunnel responses with few samples, at 28 network
   evaluations per edge instead of one. Its confidence set and repair, built in the same way, are also of similar
   quality, except on the two motors, where its repair fails. The confidence set of CAIRN contained the true edge in at
   least 98% of the cases in which the learned graph contains that edge. Over all faults this is 88%
   for even influences and 72% for the motors with a learned graph, because an edge outside the
   graph cannot enter the set. The paper reports all of this.
2. *Repair.* The same quantities rescale the affected edge without gradient steps.
   With 50 samples this is better than retraining in four of five systems. On the two motors
   the faults are too large for it and retraining is far better, so a comparison on held-out
   samples chooses between the two.
3. *Nominal bands.* Each mechanism has its own approximate null, and one width is
   calibrated on whole healthy episodes. The false-alarm probability of a further
   episode is then bounded even if the mechanisms are wrong. The earlier
   guarantee assumed that they were right. The bands do not depend on our test and improve
   a recent conformal test as well.
4. *Exact tolerance and learned graphs.* The tolerance that finite calibration requires
   replaces a band on the whole distribution function (0.037 instead of 0.132 at
   n = 1,000), and the localization result covers learned graphs and shows which graph
   errors matter.

We compare with the closest recent methods and discuss those that need a fault
simulator or active probing.
