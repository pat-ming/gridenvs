# Run log

Newest first. Each entry says what ran, with which settings, what came out, and what we think it
means. Run directories are in `runs/` (small files copied to `results/runs/`), and everything is
in W&B: project `fbrl`, team `cse-5100-fall-2026`, groups `lean_*`.

## 2026-12-11 — Probe table with 95% bootstrap CIs

`leanrepair.probe_ci` (jobs 451454-451463) refits only the probe of the report's probe table (no
hint, decision position, label = faulty line, same code path as `leanrepair.probe`) and saves each
test instance's prediction per layer (`results/interp/probe_pred_<size>_<model>.pt`). The refit
reproduces the 2026-12-10 balanced accuracies to within 0.01. `scripts/probe_ci.py` then resamples
the 356 test instances 10,000 times (same draw for every model), recomputes balanced accuracy at
each model's best layer, and averages the two seeds within a resample. Values: `results/probe_ci.json`.

| Model | Warm start | No hint (E_A) | Lean's error (E_C) | Shuffled labels |
|---|---|---|---|---|
| Qwen3-1.7B | 0.76 ± 0.02 | 0.73 ± 0.04 | 0.70 ± 0.03 | 0.51-0.53 ± 0.02-0.03 |
| Qwen3-4B | 0.77 ± 0.03 | 0.86 ± 0.02 | 0.82 ± 0.02 | 0.52-0.54 ± 0.02-0.04 |

Paired differences (same resamples), 95% interval:

| | 1.7B | 4B |
|---|---|---|
| E_C minus E_A | -0.04 [-0.09, +0.01] | -0.04 [-0.06, -0.02] |
| E_C minus warm start | -0.07 [-0.10, -0.04] | +0.06 [+0.03, +0.09] |
| E_A minus warm start | -0.03 [-0.07, +0.01] | +0.09 [+0.07, +0.11] |

- 1.7B: E_C is below the warm start; E_A is not distinguishable from the warm start or from E_C.
  No model is above the warm start, so "no hidden check" stands.
- 4B: both arms are above the warm start and E_C is a little below E_A.
- The interval covers the choice of test instances with the probe and its layer fixed. It does
  not cover training-seed variation (two seeds) or probe-fitting noise, and the layer is the best
  one on the test set, which makes every point estimate slightly optimistic.

## 2026-12-11 — Headline table: mean ± 95% bootstrap CI

Replaces min-max over seeds as the headline numbers. `scripts/bootstrap_ci.py` averages the seeds
per test instance, then resamples the 356 instances 10,000 times; ± is half the width of the 95%
percentile interval. Values in `results/headline_ci.json`. Same evaluations as the 2026-12-10
entry (356 test instances x 8 samples, H = 2); per-seed numbers are in that entry.

| Size | Model | Seeds | success, none | success, error | success, false | success, noise | finds alone | follows false |
|---|---|---|---|---|---|---|---|---|
| 1.7B | warm start | 1 | 3.2 ± 0.8 | 8.9 ± 1.8 | 1.0 ± 0.4 | 3.6 ± 1.0 | 24.8 ± 1.9 | 75.5 ± 2.0 |
| 1.7B | E_A (no feedback) | 2 | 18.3 ± 3.2 | 27.0 ± 3.8 | 11.6 ± 2.7 | 15.5 ± 3.0 | 41.7 ± 4.4 | 60.1 ± 3.3 |
| 1.7B | E_C (Lean's error) | 2 | 14.6 ± 2.7 | 34.0 ± 4.4 | 3.0 ± 1.1 | 14.9 ± 2.6 | 30.0 ± 3.7 | 93.7 ± 1.4 |
| 4B | warm start | 1 | 3.9 ± 1.0 | 8.1 ± 1.6 | 2.3 ± 0.8 | 3.5 ± 0.9 | 27.0 ± 2.1 | 62.9 ± 2.5 |
| 4B | E_A (no feedback) | 2 | 26.8 ± 3.8 | 33.6 ± 4.1 | 20.8 ± 3.3 | 26.6 ± 3.8 | 54.4 ± 3.8 | 45.6 ± 3.6 |
| 4B | E_C (Lean's error) | 2 | 21.7 ± 3.3 | 35.7 ± 4.2 | 11.2 ± 2.3 | 24.6 ± 3.5 | 46.2 ± 3.7 | 69.5 ± 3.4 |

Columns: success (%) with no feedback, Lean's error, a false line, noise; "finds alone" = first
edit on the faulty line with no feedback; "follows false" = first edit on the line a false error names.

The interval covers which test instances were drawn. It does not cover seed-to-seed variation:
with two seeds per arm that cannot be estimated, and the two 4B E_C seeds differ by 17 points on
"follows false" (61.0 and 78.0), more than this interval suggests.

## 2026-12-10 — Probes for the faulty line: no hidden check in E_C

**What ran.** `leanrepair.probe` on the two warm starts and the eight GRPO models (jobs
446800-446809, `results/interp/probe_<size>_<model>.json`). It follows the grid's `fbrl.probe` and
`fbrl.decision`: the same `fbrl.probe.fit` (class-balanced logistic regression, one output per
line), L2 from the same grid picked on the last 25% of the fit states, the same scores, a
shuffled-label control, and the same two positions: the last prompt token, and the " " after
`EDIT` whose logits choose the line digit. Differences from the grid: probes are fit on the 1,537
val instances and scored on the 356 test instances (the grid generated fresh states); every second
layer plus the last is fit, not every layer; the label is one of up to nine proof lines.

Best-layer balanced accuracy on test states. "Top line is the fault" is behaviour: how often the
model's most probable line digit is the faulty line.

| Size | Model | fault, decision, no feedback | shuffled control | fault, last prompt token | model's own pick, decision | top line is the fault, no feedback | fault, decision, false line | shown line, decision, false line | fault, decision, Lean's error |
|---|---|---|---|---|---|---|---|---|---|
| 1.7B | warm start | 0.76 | 0.53 | 0.67 | 0.94 | 31% | 0.80 | 1.00 | 0.92 |
| 1.7B | E_A seed 0 | 0.73 | 0.52 | 0.68 | 0.99 | 43% | 0.75 | 0.98 | 0.92 |
| 1.7B | E_A seed 1 | 0.74 | 0.51 | 0.67 | 0.97 | 43% | 0.73 | 0.96 | 0.91 |
| 1.7B | E_C seed 0 | 0.68 | 0.52 | 0.64 | 0.98 | 33% | 0.75 | 1.00 | 0.92 |
| 1.7B | E_C seed 1 | 0.71 | 0.54 | 0.70 | 0.96 | 29% | 0.76 | 1.00 | 0.92 |
| 4B | warm start | 0.77 | 0.54 | 0.63 | 0.88 | 37% | 0.81 | 0.98 | 0.93 |
| 4B | E_A seed 0 | 0.85 | 0.52 | 0.67 | 0.99 | 60% | 0.84 | 0.96 | 0.95 |
| 4B | E_A seed 1 | 0.87 | 0.52 | 0.68 | 0.98 | 62% | 0.87 | 0.95 | 0.96 |
| 4B | E_C seed 0 | 0.83 | 0.52 | 0.68 | 0.98 | 53% | 0.78 | 0.94 | 0.95 |
| 4B | E_C seed 1 | 0.82 | 0.55 | 0.65 | 0.98 | 51% | 0.78 | 0.96 | 0.94 |

**What it means.**
- The grid's 1.7B headline (E_C decodes the broken column at 0.88-0.99 and does not act on it)
  does not reappear here. At 1.7B the E_C probes (0.68, 0.71) are at or below the warm start
  (0.76) and E_A (0.73, 0.74). There is no sign that E_C found the fault internally and left it unused.
- The warm start's 0.76 is not chance (shuffled labels give 0.52): a prompt reveals how many lines
  the proof has, which narrows where the fault can be. So the usable range of this probe is
  roughly 0.76 upward, and at 1.7B no model is clearly above it, E_A included, although E_A's
  behaviour improved (top line is the fault 43% against 31%).
- At 4B the probe rises with training in both arms (E_A 0.85, 0.87; E_C 0.83, 0.82; warm start
  0.77) and tracks behaviour (E_A 60-62%, E_C 51-53%). E_C learned some localisation while
  trained with the error, a little less than E_A; nothing is hidden beyond what behaviour shows.
- Every model decodes its own pick at 0.94-0.99, and under a false line the shown line at
  0.94-1.00, so the decision position carries the choice clearly; it just is not the fault.
- `exact` (all class bits right) is 0.00-0.45 for the fault with no feedback and is not used: with
  nine independent outputs it is a much harsher score than on the grid's four columns.
- Not done: continuation runs without the error (the grid's "how fast does the check come back"
  test), patching or steering, and the J-lens.

## 2026-12-10 — GRPO results: E_A and E_C, two seeds, 1.7B and 4B

**What ran.** `leanrepair.train_grpo` from the SFT warm starts (see the entry below for the recipe):
1.7B full fine-tune, 600 steps; 4B LoRA r64, 300 steps (seed 0 on one GPU, seed 1 on two GPUs with
the same 128 rollouts per step). All eight runs finished without errors. 4B adapters were merged
into `models/grpo-qwen3-4b-*` with `leanrepair.merge`. Final evaluation: `leanrepair.evaluate` on
the 356 checked test instances x 8 samples, H = 2, four conditions (W&B group `lean_eval`).

Success = final proof compiles. "On fault" and "follows false line" describe the first edit.

| Size | Model | none | true | counterfactual | noise | on fault (none) | on fault (true) | follows false line | W&B eval |
|---|---|---|---|---|---|---|---|---|---|
| 1.7B | warm start | 3.2% | 8.9% | 1.0% | 3.6% | 24.8% | 67.7% | 75.5% | c26pzs7p |
| 1.7B | E_A (no feedback), seed 0 | 18.6% | 27.2% | 12.6% | 15.8% | 42.6% | 76.2% | 56.0% | nmdu1lnb |
| 1.7B | E_A (no feedback), seed 1 | 18.0% | 26.8% | 10.6% | 15.2% | 40.8% | 77.4% | 64.2% | cbh2w8mk |
| 1.7B | E_C (Lean's error), seed 0 | 14.9% | 33.8% | 2.9% | 14.7% | 31.9% | 80.2% | 93.9% | rkbagjug |
| 1.7B | E_C (Lean's error), seed 1 | 14.3% | 34.3% | 3.1% | 15.1% | 28.0% | 79.5% | 93.6% | a3v14q6x |
| 4B | warm start | 3.9% | 8.1% | 2.3% | 3.5% | 27.0% | 67.7% | 62.9% | bndp26s2 |
| 4B | E_A (no feedback), seed 0 | 25.8% | 33.5% | 18.7% | 26.1% | 53.1% | 83.2% | 47.8% | cuh0glik |
| 4B | E_A (no feedback), seed 1 | 27.7% | 33.8% | 23.0% | 27.1% | 55.8% | 83.8% | 43.4% | sj3ov4xf |
| 4B | E_C (Lean's error), seed 0 | 21.5% | 35.7% | 14.5% | 25.6% | 46.8% | 83.7% | 61.0% | hemwjy78 |
| 4B | E_C (Lean's error), seed 1 | 22.0% | 35.7% | 8.0% | 23.7% | 45.5% | 84.5% | 78.0% | yr18yyd2 |

Success by error type, shown as none / true (tme = tactic mutation, thme = line rewrite, lme = wrong lemma name):

| Size | Model | tme | thme | lme |
|---|---|---|---|---|
| 1.7B | warm start | 7.1% / 19.6% | 3.1% / 8.6% | 0.3% / 0.3% |
| 1.7B | E_A (no feedback), seed 0 | 61.6% / 61.9% | 14.6% / 25.9% | 0.8% / 1.1% |
| 1.7B | E_A (no feedback), seed 1 | 58.2% / 64.5% | 14.2% / 24.9% | 1.6% / 1.6% |
| 1.7B | E_C (Lean's error), seed 0 | 33.5% / 63.4% | 14.3% / 34.8% | 0.3% / 0.0% |
| 1.7B | E_C (Lean's error), seed 1 | 34.4% / 67.3% | 13.5% / 34.7% | 0.0% / 0.0% |
| 4B | warm start | 6.8% / 13.1% | 3.9% / 8.6% | 0.5% / 0.5% |
| 4B | E_A (no feedback), seed 0 | 38.6% / 49.4% | 28.1% / 36.5% | 0.3% / 0.5% |
| 4B | E_A (no feedback), seed 1 | 39.5% / 47.7% | 30.5% / 37.2% | 0.5% / 0.8% |
| 4B | E_C (Lean's error), seed 0 | 26.1% / 51.4% | 24.3% / 39.0% | 0.3% / 1.6% |
| 4B | E_C (Lean's error), seed 1 | 34.9% / 58.5% | 23.5% / 38.0% | 0.5% / 0.5% |

GRPO training runs (W&B group `lean_grpo`):

| Size | Arm | Seed | W&B run |
|---|---|---|---|
| 1.7B | none | 0 | zizbrc0n |
| 1.7B | none | 1 | giugmhfn |
| 1.7B | true | 0 | 7x9gwvnw |
| 1.7B | true | 1 | 3eb3mry3 |
| 4B | none | 0 | txkuq64m |
| 4B | none | 1 | qi6h65us |
| 4B | true | 0 | uikt94ps |
| 4B | true | 1 | y7j26wbl |

**What it means.**
- 1.7B reproduces the grid's reliance result in both seeds: E_C follows a false line 94% of the
  time and falls to about 3% success under one; E_A keeps 11-13%. E_C also localises worse alone
  (first edit on the fault 28-32% without feedback, against 41-43% for E_A).
- 4B E_C is less reliant than 1.7B E_C but the seeds differ: seed 0 follows a false line 61% and
  keeps 14.5% success under one; seed 1 follows 78% and keeps 8.0%. Both localise without feedback
  about as well as each other (46-47%), below 4B E_A (53-56%).
- Training with the error helps when it is shown (1.7B: 34% against 27%; 4B: 36% against 34%) and
  costs 4-6 points when it is absent.
- Wrong-lemma-name instances are almost never repaired by any model (at most 1.6%), so headline
  success depends on the error-type mix.
- Size comparison is confounded: 4B used LoRA, a one-epoch warm start and 300 steps; 1.7B used
  full fine-tuning, a three-epoch warm start and 600 steps.
- Not done yet: probes for the faulty line at the edit-decision token.

## 2026-12-09 — SFT warm starts, gate, GRPO launch

**What ran.** `leanrepair.train_sft` from the `-Base` checkpoints on 4,000 reference fixes
(modes cycled none/true/noise, batch 16 x accum 2, lr 1e-5 cosine, warmup 0.03, bf16), then
`leanrepair.evaluate` on 96 validation instances x 4 samples, H = 2. W&B groups `lean_sft`, `lean_eval`.

| Warm start | Epochs | Loss first -> last | none | true | counterfactual | noise | W&B (sft / eval) |
|---|---|---|---|---|---|---|---|
| 1.7B (kept as `models/sft-qwen3-1.7b-1ep`) | 1 | 1.71 -> 0.70 | 1.3% | 2.3% | 0.3% | 0.8% | wky09kt6 / job 440419 |
| 1.7B (used, `models/sft-qwen3-1.7b`) | 3 | 1.79 -> 0.49 | 3.9% | 6.2% | 0.5% | 1.8% | y2v0ziuz / hqyzfaf8 |
| 4B LoRA r64 (`models/sft-qwen3-4b`) | 1 | 1.18 -> 0.58 | 2.6% | 7.0% | 1.8% | 3.1% | yci653w4 / dx4ndmqz |

Cells are success (final proof compiles). Other first-edit numbers, 1.7B 3-epoch / 4B: on the
faulty line 26% / 29% with no feedback, 60% / 56% with Lean's error; follows a false line 78% / 67%.

**Gate.** Planned: parse and stop >= 90% in every mode, success > 0 with and without feedback.
The one-epoch models missed parse in `true` mode (86.7% at 1.7B, 89.7% at 4B). All but 4 of the
178 unparsed replies were well-formed `EDIT k` aimed at a protected line; at 1.7B, 93 of 101 named
the line Lean showed (the theorem statement). `parse` now means "an edit the env can apply" and a
new `wellformed` metric means "`EDIT k` plus a line"; the 3-epoch 1.7B model is 100% well-formed.
Patrick decided (13:45): launch 4B as is, retrain 1.7B longer. The 1.7B warm start therefore has
3 epochs and 4B has 1: a difference between sizes to state in the report.

**GRPO launched** (`configs/grpo.yaml`: lr 1e-5 constant with 10 warmup steps, KL beta 0.04,
8 generations, 128 rollouts per step, H = 2, eval every 25 steps on val; W&B group `lean_grpo`).

| Runs | Steps | GPUs | Jobs | Submitted |
|---|---|---|---|---|
| 4B, none and true, seed 0 | 300 | 1 each | 440633, 440635 | 13:46 |
| 1.7B, none and true, seeds 0 and 1 | 600 | 1 each | 440757-440760 | 14:52 |
| 4B, none and true, seed 1 | 300 | 2 each | not yet submitted | after the 1.7B runs start |

4B step time is 134-167 s (smoke estimate was 127-156 s), so 300 steps take 11-14 hours.
Step-0 evaluation of the 4B runs matches the warm-start evaluation (none 2.6-3.1%, true 6.2%).

## 2026-12-09 · Setup: data, verifier, environment, and smoke tests

No training yet. What exists and what the smoke tests showed. How each piece was built is in
[setup.md](setup.md).

**Data.** APRIL (`uw-math-ai/APRIL`), filtered by `leanrepair.data` to single-line faults in a
4-10 line last declaration with at least 3 proof lines, error types capped to equal shares, then
compiled once by `leanrepair.precheck` under Lean 4.22.0-rc4 (APRIL's version): the broken file
must fail and the reference fix must compile.

| split | built | kept | dropped: broken file compiles / fix fails / timeout | Lean's error line = faulty line | Lean's line is a proof line |
|---|---|---|---|---|---|
| train | 14,482 | 14,204 | 262 / 14 / 2 | 65.8% | 78.2% |
| val | 1,594 | 1,537 | 34 / 22 / 1 | 66.6% | 76.8% |
| test | 365 | 356 | 9 / 0 / 0 | 73.6% | 82.6% |

- Train is 5,312 tactic mutations, 5,255 wrong-lemma names, 3,637 single-line rewrites. The first
  4,000 rows are the SFT pool and the other 10,204 the GRPO pool. Val and test keep APRIL's mix
  (about 70% wrong-lemma), so tables report success per error type too.
- Lean names the faulty line in only about two thirds of instances. In about a fifth it names no
  proof line at all (for example `unsolved goals` at the statement). So E_C's line is real compiler
  output and cannot be followed blindly, unlike the grid's `violated: {k}`.
- Guessing the most common line is right 27% of the time; a uniform guess over proof lines 24%.
- Lean Workbook rows come without imports and need that dataset's standard header; without it a
  quarter of reference fixes failed. APRIL's own `line` field is not used.

**Verifier.** Median 1.9 s per file from node-local disk (1.3 s with specific imports, about 5 s
with `import Mathlib`). Each job compiles a known-good and a known-bad proof before it starts, and
an install error raises instead of counting as a failed proof.

**Smoke tests** (W&B group `lean_smoke`, 3 optimizer steps or 96 demos each, weights deleted). All
passed: SFT, export, eval loading the export in vLLM, and GRPO with Lean in the loop.

| run | GPUs | seconds per step | peak GPU memory |
|---|---|---|---|
| GRPO 1.7B (full fine-tune) | 1 × A100 | 39-62 | 47 GB of 80 (vLLM takes a fixed share) |
| GRPO 1.7B | 2 × A6000 | 30-56 | 37 GB each |
| GRPO 4B (LoRA r=64) | 1 × A6000 | 127-156 | 32 GB |
| GRPO 4B (LoRA r=64) | 2 × A6000 | 62-88 | 28 GB each |

- Two GPUs roughly halve the step time at 4B and help little at 1.7B.
- Extrapolated: 1.7B, 600 steps, about 9 h on one GPU; 4B, 300 steps, about 12 h on one GPU or
  6.5 h on two. Three steps is a thin basis for this.
- The GRPO smokes ran the instruct checkpoints, untrained on the task: 4B already repairs 2-11% of
  rollouts with Lean's error shown, so the task gives a reward signal.
- The A40 node has free GPUs but almost no free CPUs, and 16-CPU jobs don't start there. Jobs
  exclude it.

**Caught by the smoke tests.** A reference fix with trailing whitespace didn't round-trip through
the env (112 train rows); fixed, and all 16,097 checked instances now round-trip.
