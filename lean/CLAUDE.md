# Lean proof repair (CSE 5100 final project, section 7 extension)

Extends the gridenvs feedback study to Lean proof repair: train with the compiler error shown,
absent, or replaced by noise, then measure reliance on the error and whether the model can locate
the fault alone. Reference: section 7 of `../gridenvs/CSE 5100 Project Proposal - Moti & Patrick.tex`.
Patrick owns this; Moti owns the coding-agents extension.

## Filesystem scope (security rule, set by Patrick 2026-12-09)

- Read and write only under `/engrfs/project/jiaxinh/patrick/`.
- Never list, read or search anything else under `/engrfs/project/` (labmates' and other groups'
  directories), including paths that scripts in `../gridenvs/cluster/` point to.
- Do not start searches (`find`, `grep -r`, `ls`) from a parent of `patrick/`.
- Outside that tree, only what tooling needs: the session scratchpad, `/tmp` caches for W&B, and
  Patrick's own home for credentials (`~/.netrc`), the Python environment and Claude's memory.
- Downloads from the internet (packages, models, datasets) are fine; put them under `patrick/`.

## Models

Qwen3-1.7B and 4B (8B was dropped for time on 2026-12-09), so Lean and coding-agent results are comparable.

## Experiment tracking

Log every run to W&B and mirror it in this repo.

- W&B: host `https://api.forge.coreweave.com`, entity `cse-5100-fall-2026`, project `fbrl`.
  Always set the entity: the account's default entity is a personal one. Auth is in `~/.netrc`.
  Set `WANDB_CACHE_DIR` and `WANDB_DATA_DIR` under `/tmp` (the cache fails on project storage).
- Log the full resolved config (learning rate and schedule, KL beta, batch and group sizes, seed,
  model, dataset split, feedback mode), training and eval curves, and final weights as an artifact.
- In the repo: `docs/runlog.md`, newest first, one entry per run or sweep with what ran, the
  hyperparameters, the numbers, the W&B link, and what it means. Small per-run files (config,
  metrics, summary) go in `results/runs/<run>/`.
