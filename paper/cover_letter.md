# Cover letter: Neural Networks (Elsevier)

Dear Editors,

Please consider our manuscript, "CAIRN: A causally-factored, self-certifying
world model for interventional generalization," for publication in Neural
Networks.

A learned world model becomes wrong when one mechanism of its environment
changes, and usually cannot say which one. CAIRN gives every state variable
its own neural mechanism over a learned causal graph, and lets each
mechanism test its own predictions. The paper has two main contributions. First,
after an alarm every learned edge of the affected mechanism becomes a fault
hypothesis whose shape is the effect of cutting that edge in the network. The
evidence has a closed form, comes with a confidence set and with an analysis of
which edges can be told apart, and gives a repair without gradient steps that
works best for moderate changes and few samples.
No library of faults is needed. Second, each mechanism has its own approximate
null, calibrated on whole healthy episodes, which bounds the probability of a
false alarm even when the learned mechanisms are wrong. The manuscript is long because
it keeps all proofs, ablations, and negative results; most of these are in the
appendix.

An earlier version was submitted to Artificial Intelligence
(ARTINT-D-26-01176) and rejected after review. We have revised it
substantially in response. The state variables no longer have to be given, the
graph may contain longer lags and within-step edges, the learned graph is
compared with causal-discovery methods up to 2026, and the evaluation now
includes recordings from a physical wind tunnel and a simulated robot with
actuator faults. A separate document answers each comment.

On a simulated robot with silent actuator faults the bands and a recent conformal
test with one threshold calibrated by the same rule have a similar F1 over ten seeds
(0.93 and 0.90), and the bands need less than a third of the steps. The
bands are not tied to our test, and the conformal test improves with them at least
as much. The manuscript also reports where CAIRN does not win. A recent discovery
method recovers graphs of the same quality. Polynomial regressions match our
diagnosis on simulated networks once about 100 samples are available, a costlier search
over gains on the inputs of the learned network matches it throughout, no method is consistently best on the robot, and simpler regressions are better
on wind-tunnel responses. The diagnosis cannot name an edge that the learned graph
misses. In the wind tunnel, where only one healthy recording exists, a single
tolerance works better than the calibrated bands.

The code, the result files, and the scripts that produce every table are
public. The manuscript is not under consideration elsewhere, and we have no
competing interests to declare.

Sincerely,

Quang-Vinh Dang\
British University Vietnam, Hung Yen, Vietnam\
vinh.dq4@buv.edu.vn
