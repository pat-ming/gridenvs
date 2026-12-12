# Mechanistic Effects of Feedback and Verification in Post-Training

Patrick Ming and Motti Kelbessa, CSE 5100 (Fall 2026), Washington University in St. Louis.
**Paper:** [`paper/report.pdf`](paper/report.pdf) · **Runs and metrics:**
[W&B project `cse-5100-fall-2026/fbrl`](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl)

Agents trained with RL against verifiers (test suites, compilers, proof checkers) are told where
their attempt fails. That report is usually something the agent could work out itself, so training
can produce an agent that keeps looking for the problem or one that waits to be told, and the reward
can't tell them apart. We test which one training produces, in a $4\times4$ grid-repair task where
the hint is a function of the grid (so it can't change the best achievable return), on 4×4 Sudoku,
and on Lean proof repair with real compiler errors.

![Behavior by training condition](results/figures/behaviour.png)

In short:

- Models trained with the true hint find the problem alone far less often (41% against 100% for
  Qwen3-1.7B on the grid, 9% against 82% on Sudoku) and follow a false hint almost every time, in
  both model families. A hint that is right 80% of the time is enough. A noise or flag hint does
  none of this: what removes the skill is being told *where*.
- Most true-hint models still compute where the problem is. A linear probe reads it in the middle
  layers, and the hint overrides it near the output ([`results/figures/mechanism.png`](results/figures/mechanism.png)).
- Without the hint, competence comes back on the grid but not on Sudoku, where the models stop
  exploring, and the reliance stays on both.

## What's where

```text
paper/            the report (report.tex, figures/, report.pdf)
src/gridenvs/     the grid and Sudoku environments (docs/envs.md)
src/fbrl/         play loop, SFT, GRPO, evaluation, probes, patching, splicing, J-lens, figures
src/harness/      experiment tracking and run directories
configs/          base configs, model presets and experiment overlays
sweeps/           the sweep files every array job was launched with
experiments/      one folder per finished run: config.yaml, meta.json (exact command, git
                  commit, Slurm job), summary.json; runs.csv indexes them with W&B links
results/          error bars (errorbars.md + per-seed JSON), interp outputs, figures
lean/             the Lean proof repair extension, self-contained (lean/README.md)
cluster/          Slurm scripts for the WashU engineering cluster
scripts/          one-off analysis (grid_ci.py, export_runs.py)
docs/             runlog.md (what we ran and what came out, newest first), training.md,
                  interp.md, envs.md, proposal.tex
tests/            environment and training tests
```

Checkpoints are not in the repo. Final models and metrics for every run are in the W&B project;
`experiments/runs.csv` links each run to its page.

## Reproducing

```sh
uv sync && uv run pytest
```

Every reported run can be relaunched from `experiments/<run>/meta.json`, which holds the exact
command line. A typical GRPO run on the grid, one condition and seed:

```sh
python -m fbrl.train_grpo --config configs/grpo.yaml --config configs/models/qwen3-1.7b.yaml \
    --config configs/experiments/grpo_easy_sets.yaml --config configs/experiments/grpo_arms.yaml \
    --config configs/experiments/grpo_kl.yaml --set model.name=<sft warm start> \
    --set env.mode=true --set experiment.seed=0
```

The warm start comes from `fbrl.train_sft` (`docs/training.md`), Sudoku adds
`configs/experiments/sudoku4.yaml`, and the sweep files in `sweeps/` list the condition and seed of
each array task. On the cluster, `cluster/job.sbatch` runs one sweep line per task (or several per
GPU with `PER_GPU`). Error bars come from `python -m fbrl.errorbars`, figures from
`python -m fbrl.figures`, and the probing and intervention tools are described in `docs/interp.md`.
