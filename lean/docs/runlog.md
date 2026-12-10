# Run log

Newest first. Each entry says what ran, with which settings, what came out, and what we think it
means. Run directories are in `runs/` (small files copied to `results/runs/`), and everything is
in W&B: project `fbrl`, team `cse-5100-fall-2026`, groups `lean_*`.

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
