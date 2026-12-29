# Cover letter: Neural Networks (Elsevier)

Dear Editors,

Please consider our manuscript, "CAIRN: A causally-factored, self-certifying
world model for interventional generalization," for publication in Neural
Networks.

A learned world model becomes wrong when one mechanism of its environment
changes, and usually cannot say which one. CAIRN gives every state variable
its own neural mechanism over a learned sparse causal graph, and lets each
mechanism test its own predictions with a betting martingale. An alarm names a
variable, and only that mechanism has to be refitted. The paper gives the
exact tolerance that finite calibration requires, a gate that keeps lifetime
false-alarm control and still reacts to late changes, and an analysis of which
errors of a learned graph damage localization.

An earlier version was submitted to Artificial Intelligence
(ARTINT-D-26-01176) and rejected after review. We have revised it
substantially in response. The state variables no longer have to be given, the
graph may contain longer lags and within-step edges, the learned graph is
compared with causal-discovery methods up to 2026, and the evaluation now
includes recordings from a physical wind tunnel and a simulated robot with
actuator faults. The file `response_to_reviewers.md` answers each comment.

The manuscript also reports where CAIRN does not win. A recent discovery
method recovers graphs of the same quality. In the wind tunnel a recent
conformal test localizes equally well once its threshold is set on nominal data,
although it reacts more slowly; on the robot it is less accurate but faster. The
tolerance has to be set on nominal data from each system.

The code, the result files, and the scripts that produce every table are
public. The manuscript is not under consideration elsewhere, and we have no
competing interests to declare.

Sincerely,

Quang-Vinh Dang
British University Vietnam, Hung Yen, Vietnam
vinh.dq4@buv.edu.vn
