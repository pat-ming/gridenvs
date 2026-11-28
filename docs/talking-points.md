# Talking points

Ideas worth raising when presenting, beyond the numbers.

## A hint during training can produce a hidden capability nobody designed

Safety work builds "password-locked" models by hand to study sandbagging: models that hold a
capability back until a little fine-tuning brings it out. Here RL with a helpful hint (the true
`violated: {k}` line) produced the same thing on its own. In 3 of 5 1.7B θ_C seeds the model
learned to find the broken column, didn't act on it, and expressed it within 25–50 steps once the
line was gone.

The practical point: if you evaluate a model trained with privileged feedback by its behavior
without that feedback, you underestimate what it can do. The decision-position probe ranked how
fast each seed recovered; its line-free behavior did not (s0 had the lowest P(broken) of the
strong seeds and recovered fastest).

Evidence: run log entries of 2026-11-28 (decision probes, continuations, prediction for s3/s4).
Being tested further: probe vs. steps-to-recover over 16 checkpoint continuations.
