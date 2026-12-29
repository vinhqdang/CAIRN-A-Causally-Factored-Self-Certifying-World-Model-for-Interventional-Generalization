# Response to the reviews of ARTINT-D-26-01176

We thank the Associate Editor and the reviewer. Each comment is quoted and
followed by what we changed. Section names refer to the revised manuscript.

## Associate Editor

> "some assumptions are not general enough for applicability in real problems"

Three assumptions are relaxed. The state variables and their number may be
unknown (Question 1). The graph may contain several lags and within-step edges
(Weakness 2). The monitoring analysis now treats learned mechanisms and learned
graphs, and separates the error that calibration can remove from the error that
it cannot. The assumptions that remain are listed under "Limitations". The most
important ones are the absence of unobserved common causes and a tolerance that
is set on nominal data and is not certified.

> "the experimental evidence is limited to a simple synthetic problem tailored
> to demonstrate the proposed solution"

The revision adds recordings from a physical wind tunnel, a simulated robot
with actuator faults, and comparisons with recent published methods. We ran the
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
  the model is deployed on another. CAIRN reaches an F1 of 0.73 and 0.74 in the
  two directions.
- **HalfCheetah.** One of six motors silently loses torque. CAIRN reaches an F1
  of 0.77.

Both are compared with conditional conformal test martingales, WATCH, CUSUM,
ensemble disagreement (wind tunnel), StableRCA, and tsDCI. At their published
thresholds the recent sequential tests raise many false alarms and reach at most
0.43. For a fair comparison we also set their thresholds on the same nominal data
as our tolerance. In the wind tunnel conditional CTM then localizes slightly
better than CAIRN (0.77 and 0.76) but needs 1,286 and 1,100 steps where CAIRN
needs 226 and 167. On HalfCheetah conditional CTM and WATCH reach 0.57 and are
faster than CAIRN (146 and 190 steps against 286). No single tolerance suits both systems. We
report this as a limitation and choose the tolerance on nominal data.

In the wind tunnel the full chain is tested: the graph is learned, the gates
raise alarms, and only the mechanisms that alarmed are refitted. On HalfCheetah
learning and monitoring are tested together, but the refit is given the name of
the faulty joint. We do not establish a benefit for planning and say so.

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

CAIRN is on par with SC3D and localizes better than the other recent methods
under Gaussian noise. With first-order dynamics nearly all methods succeed and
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
within-step edges raise the share of faults for which the correct joint ranks
first from 67% to 95%.

### Weakness 3: novelty of the e-gate

> "it is largely constructed from established betting e-process and calibration
> techniques"

The gate does build on established techniques, and we now say precisely what is
new. (i) The exact tolerance that a finite calibration set requires replaces a
band on the whole distribution function; at n = 1,000 it is 0.037 instead of
0.132. In simulation this finds a shift of 0.2 standard deviations in 96% of the
runs, against 41% for conditional conformal test martingales. (ii) A mixture
over starting times keeps the lifetime guarantee without restarts and shortens
the delay for late changes, for example from 342 to 159 steps for a shift of 0.5
standard deviations. (iii) The localization result covers learned graphs and
shows which graph errors matter. We also state that on real systems the exact
tolerance alone is too small, because the error of the learned mechanisms
dominates.
