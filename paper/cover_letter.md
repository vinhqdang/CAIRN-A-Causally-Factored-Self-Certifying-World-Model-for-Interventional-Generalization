# Cover letter: Neural Networks (Elsevier)

Dear Editors,

Please consider our manuscript, "CAIRN: Learning fault hypotheses from neural
world models for sequential diagnosis and repair," for publication in Neural
Networks.

Model-based fault diagnosis compares prediction errors with the signature that each
possible fault would leave. The signatures come from equations or from examples of
faults, and a neural world model has neither. The manuscript shows that a network
trained only on healthy data already contains such signatures. If each state variable
has its own neural mechanism over a learned graph, the network can be asked how its
prediction would change if one input were weakened. We use the answer three times: to
bet on changes that a calibration test cannot see, to rank the edges after an alarm
with closed-form evidence and a confidence set, and to repair the prediction without
gradient steps. We state what each step guarantees and under which assumptions, quantify what a
monitor loses when it ignores the inputs, and run the whole loop through repeated
faults and recovery.

We believe the manuscript suits Neural Networks because the learned network itself is
the source of the hypotheses, and because the results concern the reliability of
neural models after deployment.

The manuscript reports where the method does not win. Nonlinear regressions on the
residuals come close to our diagnosis from about 100 samples on. Recursive least squares
predicts as well as the loop where effects are additive, and alarms from CUSUM serve the
loop better on simulated motors. The bets on
the inputs do not help on a simulated robot. A refit is the better repair for severe
faults. An edge that the learned graph misses cannot be named.

The code, the result files, and the scripts that produce every table are public. The
manuscript is not under consideration elsewhere, and we have no competing interests to
declare.

Sincerely,

Quang-Vinh Dang\
British University Vietnam, Hung Yen, Vietnam\
vinh.dq4@buv.edu.vn
