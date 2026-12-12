# Lean proof repair

The Lean extension of *Does RL Build a Circuit the Environment Already Runs?* (section 7 of the
proposal in `../gridenvs`): does a model still learn to find the faulty line of a proof itself when
the environment hands it Lean's error?

```text
src/leanrepair/   data builder, Lean verifier, environment, play loop, SFT, GRPO, eval
configs/          sft / grpo / eval, and model presets
cluster/          Slurm scripts for the WashU cluster
data/             APRIL (downloaded) and the instances built from it
verifier/         Lake project pinning Lean 4.22.0-rc4 and Mathlib; lean-bundle.tar
docs/runlog.md    what we ran and what came out
results/runs/     small files from every run (config, metrics, summary)
```

Training and tracking reuse `fbrl` and `harness` from `../gridenvs` as libraries. See
`docs/setup.md` for how each piece was built and how to run it.
