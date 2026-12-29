# Cover letter: Neural Networks (Elsevier)

Dear Editors,

Please consider our manuscript, "CAIRN: A causally-factored, self-certifying
world model for interventional generalization," for publication in Neural
Networks.

A learned world model becomes wrong when one mechanism of its environment
changes, and usually cannot say which one. CAIRN gives every state variable
its own neural mechanism over a learned sparse causal graph, and lets each
mechanism test its own predictions. The paper has two main contributions. First,
after an alarm every learned edge of the affected mechanism becomes a fault
hypothesis whose shape is the nonlinear effect of cutting that edge. The
evidence has a closed form, comes with a confidence set and with an analysis of
which edges can be told apart, and gives a repair without gradient steps that
works best for moderate changes and few samples.
No library of faults is needed. Second, each mechanism has its own approximate
null, calibrated on whole healthy episodes, which bounds the probability of a
false alarm even when the learned mechanisms are wrong.

An earlier version was submitted to Artificial Intelligence
(ARTINT-D-26-01176) and rejected after review. We have revised it
substantially in response. The state variables no longer have to be given, the
graph may contain longer lags and within-step edges, the learned graph is
compared with causal-discovery methods up to 2026, and the evaluation now
includes recordings from a physical wind tunnel and a simulated robot with
actuator faults. The file `response_to_reviewers.md` answers each comment.

On a simulated robot with silent actuator faults, these gates are about as
accurate as recent conformal tests with one threshold calibrated by the same
rule, and need less than a third of their delay. The calibration is not tied to
our test: a recent conformal test improves with it at least as much. The manuscript also reports where CAIRN does not
win. A recent discovery method recovers graphs of the same quality, a linear
effect diagnoses as well when influences are nearly linear, the diagnosis cannot
name an edge that the learned graph misses, and in the wind
tunnel, where only one healthy recording exists, a single tolerance works better
than the calibrated bands.

The code, the result files, and the scripts that produce every table are
public. The manuscript is not under consideration elsewhere, and we have no
competing interests to declare.

Sincerely,

Quang-Vinh Dang
British University Vietnam, Hung Yen, Vietnam
vinh.dq4@buv.edu.vn
