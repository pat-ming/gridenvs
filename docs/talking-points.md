# Talking points

Ideas worth raising when presenting, beyond the numbers.

## A hint during training can produce a hidden capability nobody designed

Safety work builds "password-locked" models by hand to study sandbagging: models that hold a
capability back until a little fine-tuning brings it out. Here RL with a helpful hint (the true
`violated: {k}` line) produced the same thing on its own. In 3 of 5 1.7B θ_C seeds the model
learned to find the broken column, didn't act on it, and expressed it within 25–50 steps once the
line was gone.

The practical point: if you evaluate a model trained with privileged feedback by sampled success
without that feedback, you underestimate what it can do. Models that found the column alone in a
third of episodes checked reliably after 25–50 steps without the line.

What predicts it, tested over 21 checkpoints (run log 2026-11-29): the model's own probability on
the right answer at the decision token, even though it sits near chance (25–38%), ranks recovery
best (Spearman −0.83 to −0.87). A linear probe on the residual does worse (−0.63 to −0.76), and
sampled success worst (−0.33 to −0.49). So for auditing hidden capability, look at the output
distribution where the decision is made before reaching for probes. We predicted the opposite in
writing and were wrong, which is worth saying too.
