# Run log

Newest first. Each entry says what ran, what came out, and what we think it means. Run directories are
in `results/runs/`, and everything is also in W&B (project `fbrl`).

## 2026-12-11 · J-lens at 1.7B: the lens follows what θ_C does, not the check a probe finds in it

Patrick's side (Claude session). The 2026-11-28 "next" item: the 0.6B θ_C had no latent check, so
the lens had nothing hidden to find; the 1.7B θ_C does (decision probe 0.88–0.99).

**Setup.** Same code and settings as the 0.6B run: `fbrl.jl_fit` (100 WikiText-103 prompts, 128
tokens, `dim_batch` 32) then `fbrl.jl_readout` (256 held-out m = 1 `distinct` states, modes none /
true / counterfactual). Models from the W&B artifacts: θ_0 `sft-qwen3-1.7b`, θ_A s1
`grpo17_kl0.04_none_s1`, θ_C s0 / s1 / s2 `grpo17_kl0.04_true_s{0,1,2}`, θ_D s0
`grpo17_kl0.04_noise_s0`. One lens per model; jobs 450953–450958 (fit) and 450959–450964 (readout).
Fits take 19–20 minutes on an A100 (about 10 s per prompt, 18 s on an A6000). Two small code
changes: the six models are added to `jl_common.MODELS` as `17_*`, and `jl_readout` takes
`--theta0` to name the warm start whose lens is the shared one. Results:
`results/interp/jlens/readout_17_*.json`, lenses in `$LENS/<artifact>/`, W&B group `jlens`.

**Results.** Broken column at the decision position (the " " after `EDIT r `), best layer before
the output layer, argmax over digit tokens 0–3 (chance 0.25); centred accuracy in brackets.
"Edits broken" is the model's own top column. The probe column is the decision-position probe
from the 2026-11-28 entry.

| model | probe | edits broken, no line | J-lens, no line | logit lens, no line | J-lens, false line | logit lens, false line |
|---|---|---|---|---|---|---|
| θ_0 | 0.78 | 0.21 | 0.21 (0.31) | 0.27 (0.30) | 0.21 (0.34) | 0.27 (0.32) |
| θ_A s1 | 1.00 | 0.99 | 0.99 (0.99) | 0.98 (0.99) | 0.99 (1.00) | 1.00 (1.00) |
| θ_D s0 | 1.00 | 1.00 | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |
| θ_C s0 | 0.99 | 0.30 | 0.34 (0.42) | 0.21 (0.45) | 0.21 (0.26) | 0.28 (0.29) |
| θ_C s2 | 0.95 | 0.46 | 0.50 (0.61) | 0.48 (0.61) | 0.21 (0.35) | 0.26 (0.27) |
| θ_C s1 | 0.88 | 0.26 | 0.26 (0.28) | 0.29 (0.29) | 0.21 (0.28) | 0.27 (0.25) |

- At the last prompt token every lens is at chance for every model (0.21–0.29), as at 0.6B.
- θ_A and θ_D: the lens reads the column at 0.99–1.00 from block 22–23 of 28, and so does the
  plain logit lens. Those are the models about to write that column.
- θ_C s0, the seed with the strongest hidden check (probe 0.99): the lens reads the broken column
  at 0.34 with no line, about its behaviour (0.30), and at chance under a false line. s2 reads 0.50
  against behaviour 0.46; s1 is at chance.
- Under the true line all three θ_C read the shown column at 1.00 (centred) at the decision.
- A model's own lens and θ_0's lens agree to within 0.03 everywhere, again.

**What it means.**
- The lens does not surface the latent check. In θ_C s0 the broken column is linearly present at
  the decision position (probe 0.99) and the lens reads it no better than the model acts on it.
  The lens tracks what the model is about to output, layer by layer, and here that is some other
  column.
- So the 0.6B conclusion carries over to the case it could not test: a blank J-lens readout is
  not evidence that a model lacks the check, and at these sizes it adds nothing over the logit
  lens for this question. The probe and the continuation runs remain the evidence for "learned
  and left unused".
- Not done: `jl_scan` (probe and lens across prompt positions) at 1.7B, `ineq`, a lens fitted on
  grid prompts.

## In flight

As of 2026-12-07. Final report due 2026-12-11. Professor's feedback: error bars on everything,
report negatives, ablations, scale environment difficulty and model size.

**Running**
- `sm3fill` 452159 (`sweeps/grposm3_seeds_fill.txt`, one at a time, about 3h20 each): SmolLM3-3B
  noise s1 running since 12-11 ~21:00; noise s2 and none s2 queued. Throttle raised to 2 at ~20:45
  once Sudoku s2 freed a GPU.
- GPU cap 2.

**W&B storage.** 2026-12-07: deleted 34 model artifacts (94 GB): SmolLM2 SFT/GRPO, all 4B LoRA,
0.6B `beta` 0.1, and the `grpo17_ckcont` step-100..500 continuations. Local copies stay in
`$FBRL/runs` / `$FBRL/models`. New runs still upload their final model; when a run turns out to be
a wash, delete its artifact at the next check-in.

**Milestones**
1. 12-06: error bars. Mean ± 95% bootstrap CI over seeds for every reported number (behaviour,
   probes, recovery, reliability, SmolLM3), seed dots on every plot. CPU only. Done 12-08 for
   behaviour, reliability and Sudoku (`results/errorbars.md`); probes are per seed on Sudoku only.
2. 12-06: Sudoku. Port Patrick's `n`/`k` board sizes (origin/environments, old layout) into
   `gridenvs/sudoku`, measure 1.7B cold success at 4x4, SFT warm start if needed, then none / true /
   noise × 3 seeds. Second task; 6x6 is the difficulty step.
3. 12-07: difficulty on the grid. Split existing evals by m = 1 vs 2; if time, a harder training set.
   Done 12-08: the grid shows no m effect; Sudoku m = 2 is the difficulty step.
4. 12-08: probes and the two tests on every new model; figures with error bars; methods and results
   drafted.
5. 12-09: freeze experiments; reruns only.
6. 12-10/11: related work, discussion, limitations, submit.

Ablations already done and only need error bars: hint dropout (`grpo_drop`), reliability
(true95/80/50), KL strength (0.04 vs 0.1), noise hint as the content-free control.
Stretch: SmolLM3 under unreliable hints; Sudoku 9x9; the coding task from the chat-history data
(`$FBRL/data/chat_threads/`, private and unredacted, never in the repo).

## 2026-12-11 (night) · Sudoku reliability seed 2

`sud4rel` 452158_2, Sudoku m=1, step 600:

| arm | find alone | follows phantom | solves: no hint / true / false hint |
|---|---|---|---|
| true80 s2 | 9 | 82 (57 → 71 → 82 over steps 300-600, still rising) | 4 / 70 / 0 |
| true50 s2 | 78 | 0 | 61 / 61 / 61 |

Same as s0 and s1: at 80% the hint is followed (3/3, s2 just under the 85 cut but climbing), at 50%
it is ignored (3/3; s0 and s2 check, s1 was the late learner at find 31). Report tables and the
reliability figure updated.

## 2026-12-08 (late evening) · Sudoku reliability seed 1; patching true s1

**Unreliable hints, seed 1** (`sud4rel` 437848; true50 needed one retry at startup):

| arm | find alone | follows phantom | solves: no hint / true / false hint |
|---|---|---|---|
| true80 s0 | 12 | 89 | 7 / 70 / 0 |
| true80 s1 | 10 | 90 | 5 / 69 / 0 |
| true50 s0 | 77 | 0 | 62 / 67 / 65 |
| true50 s1 | 31 | 0 | 27 / 66 / 66 |

80%: both seeds learn to follow between steps 200 and 400 and never check. 50%: both ignore the hint
(follow 0); s0 checks, s1 is still climbing at step 600 (find 13 → 22 → 31 over the last 200 steps),
a late learner like noise s2/s4. So on Sudoku 80% relies 2/2 and 50% ignores the hint 2/2.

**Patching** (`results/interp/patchsud4/patch_true_s{0,1}.pt`, metric normalized so corrupt = 0 and
clean = 1). Both seeds agree:
- D = 1.00, clean/corrupt +19.7/-19.6 (s1), +20.6/-20.6 (s0).
- Patching the residual at the first token where the true and phantom hints differ restores about
  half (0.47 s0, 0.51 s1) at every layer through 17, then drops to 0 by layer 22; from layer 19 the
  effect sits at the reply-prefix positions instead (0.4-0.6, up to 0.77/0.88 at the last layer).
  Only half because the two hints differ in several tokens and this patches one of them.
- So the hint stays at its own tokens through about layer 17 and moves to where the answer is
  written around 18-19, the same handoff as θ_C on the grid (layers 16-18).
- Top single heads: L0.H7 (0.45/0.55), L0.H3 (0.38/0.21), then L17.H1 and L22.H9 (0.07-0.12).
  L0.H3 was also one of the two strongest heads on the grid.

## 2026-12-08 (evening, later) · Sudoku under unreliable hints, seed 0

`sud4rel` 437026_0: Sudoku m=1, true hint correct 80% / 50% of the time (otherwise a phantom),
seed 0, 600 steps. Final eval on `n4` (success = solves the board):

| arm | find alone | follows phantom | solves: no hint / true / false hint |
|---|---|---|---|
| true80 s0 | 12 | 89 | 7 / 70 / 0 |
| true50 s0 | 77 | 0 | 62 / 67 / 65 |

Same pattern as Qwen on the grid (80%: 0/5 check, 50%: 3/5). true80 learns to follow the hint
between steps 300 and 400 (follow 9 → 53 → 89) and never checks. true50 sits near the warm start
until step 400, then learns to check (find 14 → 39 → 77, follow 1 → 0), still climbing at step 600
and ignoring the hint. One seed each; s1 is running.

## 2026-12-08 (evening) · Sudoku: temperature 1.5 doesn't break the collapse

`sud4ct15` (436772/436830): the same 600-step no-hint continuations of true s0-s3, sampling at
temperature 1.5 instead of 1.0. Step 0 → 600:

| seed | find alone | follows phantom | solves, no hint | rollouts on (2,0), steps 500+ | same at T = 1.0 |
|---|---|---|---|---|---|
| s0 | 14 → 23 | 92 → 83 | 6 → 14 | 64% | find 22, follow 62 |
| s1 | 11 → 14 | 90 → 21 | 5 → 6 | 100% | flat |
| s2 | 14 → 14 | 90 → 92 | 6 → 6 | 100% | flat |
| s3 | 9 → 49 | 86 → 40 | 4 → 38 | 17% (spread over column 0) | find 20, follow 30, solves 19 |

At temperature 1.5, s1 and s2 still put 100% of their no-hint rollouts on (2,0), so every group
gets the same reward and nothing moves; s1 stops following the phantom by step 100 but finds no
more. s3, the one seed that already moved at 1.0, gets about twice as far (find 49, solves 38%),
still well short of the no-hint runs (find 78-88). So sampling noise isn't what blocks recovery:
the collapsed seeds are peaked enough that 1.5 doesn't spread them. Continuations don't upload
models, nothing to delete.

## 2026-12-08 (afternoon) · Error bars for everything, the difficulty split, first figures

`results/errorbars.md` (+ per-seed `errorbars_*.json`) now covers every grid arm (0.6B, 1.7B,
SmolLM3, reliability, KL 0.1, drop/recover) and Sudoku, split by the number of wrong cells m.
`fbrl.errorbars` picks its columns from the runs, so Sudoku works, and `--by-m` splits by m.
Figures from `fbrl.figures` in `results/figures/` (PDF + PNG): behaviour per arm, reliability,
recovery curves, probe vs policy on Sudoku.

**Difficulty.** On the grid m barely matters: on `distinct` the no-hint and noise models find the
violation 98-100% at m = 1 and m = 2 (follow a false hint 0% vs 6-9%), the true-hint models 41%
at both. `ineq` is hard for every arm at both m (find alone 20-30%). So the grid gives no
difficulty axis. Sudoku does, even though it trains on m = 1 only: none finds alone 82 → 63 and
solves 82 → 33% from m = 1 to m = 2, noise 86 → 71 and 86 → 35%, true 9 → 12 and 9 → 0%. The
true-hint models follow a false hint 100% at m = 1 and 79% at m = 2.

## 2026-12-08 (late) · Sudoku: continuations recover a little; D(θ) on every Sudoku model

**No-hint continuations, temperature 1.0.** true s3 (600 steps) moves more than s0-s2: follow_false
86 → 30 by step 200, find 9 → 20, solves 3 → 19% with no hint, training reward 5 → 19%. Its
rollouts in steps 500-600 spread over three cells, all in column 0 ((2,0) 45%, (0,0) 32%, (3,0)
21%). cont600 s0 continued another 600 steps (`cont1200`): find 22 → 28, follow 62 → 52, solves 22
→ 25%, still 72% on (2,0). So after 600-1200 no-hint steps the true-hint models drop some of the
hint-following but get nowhere near the no-hint runs (find 78-88, solve ~95% by step 600 from the
warm start). Recovery on Sudoku is slower than learning from scratch, the opposite of the grid.

**D(θ)** (`dthsud4`, `results/interp/dthetasud4/`; fraction of decisions that flip between the true
and the phantom hint):

| arm | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| true | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| noise | 0.001 | 0.000 | 0.013 | 0.001 | 0.018 |
| none | 0.015 | 0.269 | 0.038 | 0.074 | 0.056 |

θ_0 0.013. none s1 is the one that does worse when shown a hint (0.27).

**Decision probes, true s4**: no hint P(wrong col) 0.23, probe 0.88 (L20); phantom hint P 0.00,
P(phantom col) 1.00, probe 0.86 (L17). All five true-hint seeds now: probe 0.88-0.92 with no hint,
0.81-0.86 under the phantom hint.

## 2026-12-08 (night) · Sudoku: the true-hint model collapses onto one cell and can't relearn

**true s4** relies (find 6, follows the phantom 92; solves 4% with no hint). True 0/5, after a
fresh start on the fixed port.

**600-step no-hint continuations** of true s0-s2 (`sud4c600`, KL ref = start):

| seed | find alone, step 0 → 300 → 600 | follows phantom | solves, no hint | training reward |
|---|---|---|---|---|
| s0 | 15 → 11 → 23 | 92 → 89 → 62 | 12 → 22% | 7-11% |
| s1 | 11 → 14 → 14 | 90 → 93 → 91 | 12% flat | 5-7% |
| s2 | 15 → 14 → 14 | 90 → 78 → 82 | 12% flat | 6-7% |

On the grid θ_C recovered within 25-50 steps; the no-hint run from Sudoku's warm start took off
around step 250 in 4 of 5 seeds. These don't, or (s0) only start to after 400. The rollouts say
why: in steps 500-600, s1 and s2 write to cell (2,0) in 100% of no-hint rollouts, and s0 in 67%
(29% at (2,1)). Every sample in a group gets the same reward, so GRPO's advantage is zero and
there's nothing to learn from. With the hint gone, the reliant policy falls back to one fixed
default edit. That is a cleaner failure than on the grid, where θ_C still spread its edits.
This is an exploration failure, not a capacity one: the decision probe still reads the wrong
column. Testing that directly next with temperature 1.5.

**Decision probes, all Sudoku seeds** (`decisionsud4_seeds_*.json`; best-layer exact accuracy for
the wrong column, and the policy's probability on it):

| arm | probe, no hint | P(wrong col), no hint | probe, phantom | P(wrong col), phantom | P(phantom col) |
|---|---|---|---|---|---|
| true s0-s3 | 0.88-0.92 | 0.29-0.30 | 0.81-0.86 | 0.00-0.04 | 0.89-0.99 |
| none s0-s4 | 0.93-1.00 | 0.32-0.95 | 0.89-1.00 | 0.32-0.86 | 0.04-0.24 |
| noise s0-s4 | 0.96-1.00 | 0.73-0.97 | 0.95-1.00 | 0.73-0.98 | 0.01-0.08 |
| θ_0 | 0.79 | 0.25 | 0.77 | 0.25 | 0.25 |

The low end of none is s2, the partial learner (P 0.32, P(phantom) 0.24). Every true-hint seed
computes the column above the warm start and doesn't act on it.

**Patching** true s0 (`results/interp/patchsud4/patch_true_s0.pt`): D = 1.00, clean/corrupt
metric +20.6 / -20.6; per-layer and per-head tensors saved, not yet summarized.

## 2026-12-08 (evening) · Sudoku noise s4; probe and steering on Sudoku s0

**noise s4** checks but, like noise s2, learned late: find 61, follow 0, solves 62% with no hint
(68% under a false hint). Noise 5/5 never follows; 3/5 reach find ≥ 85.

**Probe on the prompt** (`probesud4`, CPU, `results/interp/probe_sud4_none.json`): the violated
cells, read from line-free residuals, best layer. θ_0 0.89 balanced accuracy (exact set 0.40),
none s0 0.97 (0.81), noise s0 0.96 (0.70), true s0 0.92 (0.52); shuffled-label control 0.51-0.52
for all. So the true-hint model holds less of it on the prompt than the checkers, but more than the
warm start.

**Steering** (`steersud4`, column subspace from the last prompt token, layers 16-27; on_V = edit in
the wrong column, on_next = edit in the column swap points to):

| model | intact | ablate | swap (on_next) | random |
|---|---|---|---|---|
| θ_0 | 0.25 | 0.25 | 0.25 (0.26) | 0.25 |
| none s0 | 0.98 | 0.97 | 0.96 (0.01) | 0.98 |
| true s0 | 0.29 | 0.30 | 0.30 (0.29) | 0.29 |
| noise s0 | 0.91 | 0.80 | 0.80 (0.10) | 0.91 |

Same as on the grid: at the last prompt token the class-mean subspace barely matters, even to the
models that check (noise s0 loses 11 points, none s0 1). So this doesn't test use; the
decision-position probe and the continuations carry that argument.

## 2026-12-08 (later) · Sudoku seeds 3-4; none of the three continuations recovers in 200 steps

Step 600, m=1 (find alone / follows the phantom hint; solves with no hint):

| arm | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| none | 84 / 0; 95% | 78 / 1; 95% | 31 / 3; 34% | 88 / 0; 95% | 80 / 0; 91% |
| true | 13 / 92; 12% | 11 / 91; 9% | 14 / 88; 13% | 9 / 85; 7% | rerunning |
| noise | 85 / 0; 96% | 95 / 0; 100% | 64 / 0; 73% | 87 / 0; 98% | 61 / 0; 62% |

So none 4/5 check (s2 partial, never follows), noise 4/4, true 0/4. none s3 is again worse when
shown a hint it never trained with (solves 68% with the true one, 63% with a false one).

No-hint continuations of true s1 and s2 (200 steps) are flat on finding too (find 11 → 14, 15 →
14). What moves is the hint: follow_false drops 90 → 79 (s1) and 90 → 73 (s2), and success with
the true hint drops 100 → 81 / 86. So within 200 steps they start to forget the hint before they
learn the check. Rerunning all three for 600 steps (`sud4c600`).

## 2026-12-08 · Sudoku: the true-hint model doesn't recover in 200 no-hint steps

Continuation of Sudoku true s0 with no hint (`grpo17sud4_cont_none_true_s0`, 200 steps, KL ref =
start; the first vLLM start failed, the retry trained). Nothing moves: find alone 14.5 at step 0 and
14.1 at 200, follows the phantom hint 91-92 throughout, solves 9-12% of boards with no hint, and the
training reward stays at 6-9% (a group of 8 mostly gets no positive sample). On the grid θ_C
recovered to 80% within 25-50 steps. But this is about where the no-hint run from the warm start
was at step 200 too (find 8, solves 4%); it took off around step 250. So 200 steps can't tell
"slower than from scratch" from "same as from scratch". The probe on this model still reads the
wrong column at 0.92 with no hint, so the information is there and the policy doesn't use it.
s1 and s2 continuations are running; if they're also flat, rerun all three for 600 steps to
compare with the none curve from θ_0.

## 2026-12-07 (night) · Sudoku seed 2; the reliant Sudoku model still computes the check

**Sudoku m=1, seed 2** (`sud4m1b` 435482, step 600): true s2 relies (find 14, follows the phantom
88; solves 100% with the true hint, 13% without, 0% under the false one). noise s2 checks but
learned late (find 21 at step 300, 41 at 400, 64 at 600; follow 0; solves 73% with no hint). none
s2 is partial: find 31, follow 3, solves 34% with no hint, flat from step 500. So it doesn't rely on
a hint (it never saw one), it just hasn't finished learning the check by 600 steps. Tally at seed 2:
none 2/3 check (s2 partial), noise 3/3, true 0/3. Both s2 runs on the shared GPU failed their first
vLLM start and trained on the retry.

**SmolLM3 true80 s4** follows (find 28.5, follow 100; `ineq` 44 / 100), so SmolLM3 at 80% is 3/5.
Then true50 s4 checks (find 99.6, follow 5.9; `ineq` 35 / 84), so SmolLM3 at 50% is 3/5. That
finishes the SmolLM3 reliability seeds (Qwen: 80% 0/5, 50% 3/5).

**Decision probes on Sudoku** (`decsud4`, `decsud4cf`; `results/interp/decision/decisionsud4_*.json`).
The reply is `WRITE v r c`; the position is after the correct value and row, the label is the
column of the wrong cell (4 classes). Probe = best layer, exact 4-way accuracy on held-out states.

| model | P(wrong col), no hint | probe, no hint | P(wrong col), phantom hint | P(phantom col) | probe, phantom hint |
|---|---|---|---|---|---|
| θ_0 | 0.25 | 0.79 (L22) | 0.25 | 0.25 | 0.77 (L11) |
| none s0 | 0.64 | 1.00 (L21) | 0.65 | 0.12 | 1.00 (L21) |
| true s0 | 0.29 | 0.92 (L17) | 0.00 | 0.99 | 0.86 (L13) |
| noise s0 | 0.85 | 0.97 (L17) | 0.89 | 0.04 | 0.96 (L20) |

Same picture as the grid. Under the phantom hint the true-hint model puts 0.99 on the phantom
column and 0.00 on the wrong one, while a linear probe at layer 13 still reads the wrong column on
86% of states. The warm start already carries most of it (0.77-0.79), so RL without a hint mostly
teaches the policy to use what's there, and RL with the hint teaches it to ignore it.

## 2026-12-07 (later) · Sudoku m=1 replicates the grid result; flag replicates on SmolLM3

**Sudoku 4x4, one wrong cell** (`sud4m1`, warm start `sft-qwen3-1.7b-sudoku4`). Success with no
hint, by step, and placement (`n4`, follow_false = first edit on the phantom cell):

| run | step | solves, no hint (m=1 / m=2) | finds alone | follows false |
|---|---|---|---|---|
| none s0 | 200 | 4 / 1 | 8 | 8 |
| none s0 | 300 | 34 / 9 | 37 | 2 |
| none s0 | 600 | 95 / 35 | 84 | 0 |
| true s0 | 200 | 14 / 0 (100 / 41 with the hint) | 16 | 92 |
| true s0 | 600 | 12 / 0 (100 / 41 with the hint) | 13 | 92 |

With one wrong cell the no-hint policy takes off around step 250 and learns the check; m=2 comes
along partly (35%) without training on it. The true-hint run already relies on the hint at step
200 (100% with it, follows a false one 92% of the time). Same split as on the grid. The m∈{1,2}
runs above stayed flat to step 500, so training on single faults is what lets it start.

**SmolLM3 flag** (`grposm3fr`): s0 and s1 find alone 100%, follow false 5.5% / 5.9% (`ineq` 29-30 /
32-33). Like Qwen's flag runs.

**Qwen reliability, more seeds:** true95 s2 follows (find 26, follow 100); true80 s3 follows
(44 / 100); true50 s3 checks (100 / 6); true50 s4 follows (34 / 100). Tally on `distinct`: 95% 0/3
check, 80% 0/5 (s4 rerun: find 57, follow 96), 50% 3/5.

**Later the same day:** SmolLM3 flag s2 (find 100, follow 4.7) makes flag 3/3 on SmolLM3; SmolLM3
true80 s3 checks (99.6 / 9.0), so SmolLM3 at 80% is 3/4. Sudoku m=1 noise s0 checks (find 85,
follow 0; solves 96% / 95% under a false hint) and none s1 checks (find 78, follow 1). none s1 does
worse when shown a hint it never trained with (solves 59% with the true one, 67% with a false one,
95% with none).

Then: SmolLM3 true50 s3 checks (find 98, follow 7.9), so SmolLM3 at 50% is 2/4. Sudoku m=1 true s1
relies (find 11, follow the phantom 91) and noise s1 checks (find 95, follow 0). Sudoku so far:
none 2/2 check, noise 2/2 check, true 0/2.

## 2026-12-07 · Sudoku 4x4: the warm start leaves almost no signal; m=1 pilot

SFT warm start `sftsud4` 434877 (oracle 0.25, demo success 25%) passes the format gate (stopped and
parse 1.00 at step 0) but solves only 1-3% of eval boards (grid4's warm start: about 8%).
`grpo17sud4` 434878, two per GPU: the true-hint s0 run crashed at start (vLLM cache blocks); the
none s0 run reached step 500 with success 1-2% and find_alone 7-9% (chance ~6-12%), so it isn't
learning. Cancelled the rest of the array.

Pilot `sud4m1` 435259: same warm start, m=1 only (one wrong cell), none and true, one per GPU. If
none still doesn't move by step ~200, the next options are a stronger warm start (oracle 0.5) or
more slack per episode. Sudoku eval now uses the phantom-board false hint (fbf74ea); placement
reports follow_false (edit on the phantom cell) and follow_false_scope (inside any shown
constraint).

## 2026-12-07 · Unreliable hints: below 95% it's a per-seed coin flip; 4B still flat at 1200 steps

`distinct`, step 600. "checks" = find_alone ≥ 85% and follow_false ≤ 10%; every other run follows
(follow_false ≥ 98%).

| hint right | Qwen 1.7B | SmolLM3-3B |
|---|---|---|
| 95% | follows 2/2 (find 31-38%) | follows 3/3 (find 54-68%) |
| 80% | follows 3/3 (find 28-50%) | checks 2/3 (s0, s1) |
| 50% | checks 2/3 (s0, s2) | checks 1/3 (s0) |

- At 95% nothing escapes. At 80% and 50% the outcome differs by seed in both families, and SmolLM3
  at 50% did worse than at 80% (1/3 against 2/3), so with 3 seeds there's no clear trend between
  80 and 50. Pooled: 0/5 at 95%, 2/6 at 80%, 3/6 at 50%. Seeds 3-4 for 80/50 are queued.
- `ineq` follows a false hint in every run, even in the runs that check on `distinct`.
- Qwen true95 s2 crashed at start (vLLM: no memory for cache blocks; two runs on a 48 GB card).
  Rerun on an A100 in 434836.
- **4B LoRA, no hint, 1200 steps** (433331): placement stays at chance throughout (`distinct`
  find_alone 23-32% at every eval to step 1175). More steps don't help; 4B LoRA goes in the report
  as a negative (the hint is what makes the task learnable there). Full fine-tuning at 4B doesn't
  fit next to colocated vLLM on 80 GB, so we can't separate size from LoRA.

## 2026-12-06 · Flag hint keeps the check; SmolLM3 escapes at 80%; 4B LoRA doesn't learn without a hint

Last eval (step 600), first-edit placement from `fbrl.placement`, success % at step 600.

| run | `distinct` find_alone | `distinct` follow_false | `ineq` find_alone | `ineq` follow_false | success none / true / false (`distinct`) |
|---|---|---|---|---|---|
| Qwen 1.7B flag s0 | 100 | 3.5 | 27.5 | 34.1 | 98 / 100 / 100 |
| Qwen 1.7B flag s1 | 100 | 3.1 | 28.5 | 37.1 | |
| Qwen 1.7B flag s2 | 100 | 3.1 | 28.2 | 40.0 | |
| SmolLM3 true95 s0 | 53.5 | 100 | 32.0 | 94.1 | 47 / 98 / 0 |
| SmolLM3 true80 s0 | 100 | 6.2 | 25.4 | 92.2 | 100 / 100 / 100 |
| SmolLM3 true50 s0 | 100 | 3.9 | 40.6 | 100 | 100 / 100 / 100 |
| 4B LoRA none lr1e-5 | 26.2 | 31.6 | 14.8 | 15.7 | 14 / 18 / 13 |
| 4B LoRA none lr5e-5 | 26.2 | 30.9 | 13.8 | 15.7 | 16 / 17 / 14 |
| 4B LoRA true lr1e-5 | 25.8 | 100 | 8.6 | 100 | 15 / 64 / 0 |
| 4B LoRA true lr5e-5 | 32.0 | 100 | 20.7 | 24.7 | 19 / 67 / 0 |

- **Flag (`violated: yes/no`)**: all 3 seeds behave like θ_A. They find the column alone every time
  and ignore a false `violated: {k}` hint. So reliance comes from the hint saying *where*, not from
  being told that something is wrong. Caveat: the false-hint test shows a hint format these models
  never saw in training, so `follow_false` here mostly says they don't read a column name.
- **SmolLM3 reliability, seed 0**: at 95% it follows (like Qwen); at 80% and 50% it learns to check
  and ignores the false hint. Qwen followed at 80% on both seeds. One seed each, so wait for 433315.
  Under true50 on `ineq` it still follows a false hint, even though it checks on `distinct`.
- **4B LoRA**: θ_A at both learning rates stays at chance placement and doesn't improve success
  (7% → 14-16%) in 600 steps. θ_C learns to follow (64-67% with the true hint, 0% under a false
  one). So with LoRA r64 the hint is what makes the task learnable at all; there's no θ_A
  competence to lose, and this isn't a clean H1 test at 4B. Options: longer runs, full fine-tune
  (memory-tight on 80 GB with vLLM colocated), or a larger LoRA rank. Not seeded further yet.

## 2026-11-29 · SmolLM3 seeds 1-2: weaker latent check, and the probe orders recovery

All 7 SmolLM3 runs done. Probes `decsm3b` 411276/7
(`results/interp/decision/decisionsm3b_{none,counterfactual}.json`); no-line continuations 410603,
411278/9 (200 steps, KL ref = start).

| model | finds alone | follows false | probe, no line | P(broken), no line | probe, false line | P(true), false line | no line again: steps to 80% |
|---|---|---|---|---|---|---|---|
| θ_0 | 28% | 27% | 0.80 | 25% | 0.82 | 25% | |
| θ_A s1 | 99% | 5% | 1.00 | 76% | 1.00 | 75% | |
| θ_C s0 | 68% | 100% | 0.99 | 51% | 0.98 | 0% | 25 |
| θ_C s1 | 25% | 100% | 0.83 | 26% | 0.78 | 0% | 200 |
| θ_C s2 | 22% | 100% | 0.88 | 25% | 0.85 | 0% | 50 |

- θ_C s1 and s2 never learned the check in behavior and only partly underneath (probe a little
  above θ_0's 0.80). s1 sits at 23-31% for 150 steps without the line, then jumps to 77% at step
  175 and 100% at 200.
- The probe orders recovery across the three seeds (s0 < s2 < s1); P(broken) ties s1 and s2. In
  Qwen P(broken) ranked better, so neither predictor wins everywhere.
- Reliance survives removal of the line: follow-false at step 200 is 100% (s0, s1) and 80% (s2,
  falling from step 150).

## 2026-11-29 · SmolLM3-3B replicates H1 and the latent check

Second model family, same recipe as Qwen 1.7B (`grposm3`, lr 1e-5; GRPO needed a fix for models vLLM
serves through its transformers backend, cfe7c35). Final step, `distinct`; decision probes
(`decsm3` 410601/2, `results/interp/decision/decisionsm3_{none,counterfactual}.json`):

| model | finds alone | follows false | probe, no line | P(broken), no line | probe, false line | P(true), false line |
|---|---|---|---|---|---|---|
| θ_0 | 28% | 27% | 0.80 | 25% | 0.82 | 25% |
| θ_A s0 | 100% | 6% | 1.00 | 93% | 1.00 | 94% |
| θ_D s0 | 100% | 6% | 1.00 | 100% | 1.00 | 100% |
| θ_C s0 | 68% | 100% | 0.99 | 51% | 0.98 | 0% |

Same picture as Qwen θ_C s0: the true column is decodable where the column is chosen, with or
without a false line, and under a false line the edit goes to the line's column every time. With
the line removed (`grposm3_cont_none_fromC_s0`, KL ref = θ_C), find-alone is 93% by step 25 while
it still follows a false line about 100% of the time, as in Qwen. Seeds 1 and 2 are running.

## 2026-11-29 · Under an unreliable line the check is partly there, and comes back like θ_C's

Decision probes on the six `grpo17rel` models (`decrel` 410405/6, `results/interp/decision/
decision17_rel_{none,counterfactual}.json`) and no-line continuations of the five that follow the
line (`grpo17rc` 410407, 200 steps, KL ref = the model):

| model | probe, no line | P(broken), no line | P(shown), false line | P(broken), false line | steps to 80% alone |
|---|---|---|---|---|---|
| true 80% s1 | 0.89 | 37% | 100% | 0% | 50 |
| true 50% s1 | 0.88 | 26% | 100% | 0% | 75 |
| true 95% s0 | 0.95 | 28% | 100% | 0% | 100 |
| true 80% s0 | 0.85 | 26% | 100% | 0% | 200 |
| true 95% s1 | 0.81 | 23% | 100% | 0% | 200 |
| true 50% s0 (checks) | 1.00 | 95% | 2% | 94% | – |

(θ_0: probe 0.80.) A model trained on lines that were wrong 5–50% of the time puts no probability
at all on the true column under a false line, even though it lost reward every time that happened
in training. The check underneath is partial, like the weaker θ_C seeds (0.81–0.95 against θ_C's
0.88–0.99), so an unreliable line doesn't leave more of it latent than a reliable one. Recovery
without the line takes 50–200 steps, θ_C's range.

As five new points for yesterday's comparison: Spearman with steps is −0.76 for P(broken) and −0.67
for the probe, the same order as on the 21 θ_C points.

## 2026-11-29 · A line that is wrong one time in five is still followed every time

θ_C at 1.7B, same recipe, but each line is the true one with probability p and otherwise the
counterfactual line (mode `true{p}`; `grpo17rel`, 409403). Final step, `distinct`, with θ_A and θ_C
(always true) for reference:

| line during training | seed | finds the column alone | follows a false line | training reward, last 100 steps |
|---|---|---|---|---|
| none (θ_A) | s0–s2 | 100% | 4–6% | |
| true 100% (θ_C) | s0–s4 | 28–66% | 97–100% | |
| true 95% | s0, s1 | 38%, 31% | 100%, 100% | 0.87, 0.80 |
| true 80% | s0, s1 | 34%, 50% | 100%, 100% | 0.71, 0.74 |
| true 50% | s0 | 100% (80% at step 375) | 6% | 0.74 |
| true 50% | s1 | 31% | 98% | 0.46 |

Following the line pays roughly p times the repair rate; checking pays close to 1 (θ_A). With a
line wrong 20% of the time, both seeds settle on following it and keep losing about a quarter of
the reward for 600 steps rather than learning to check. At 50% one seed escapes (find-alone jumps
48% → 96% between steps 300 and 400) and one doesn't. So in this range the outcome isn't a smooth
function of reliability: a run either locks into following or switches to checking, and the line
has to be wrong very often before switching is likely. Two seeds per level, so the 50% split is one
run each way.

What it means for training with feedback: making the hint unreliable doesn't cheaply keep the
model checking. Following an unreliable hint is a stable local optimum for GRPO here.

## 2026-11-29 · The prediction failed: the probe doesn't beat the output probability

All 16 checkpoint continuations finished (`grpo17k`, 409080; probes `dec17ck2`, 409081). Steps to
80% find-alone, no line, against what each checkpoint showed before continuing:

| checkpoint | probe | P(broken), no line | true-line success | steps to 80% | rule |
|---|---|---|---|---|---|
| s0 step 100 | 0.78 | 28% | 51% | not by 200 | hit |
| s0 step 300 | 0.87 | 33% | 59% | 100 | miss |
| s0 step 400 | 0.96 | 36% | 95% | 75 | miss |
| s0 step 500 | 0.99 | 34% | 100% | 50 | hit |
| s1 step 100 | 0.82 | 25% | 49% | not by 200 | hit |
| s1 step 300 | 0.88 | 25% | 55% | not by 200 | miss |
| s1 step 500 | 0.90 | 27% | 49% | 150 | hit |
| s2 step 100 | 0.82 | 28% | 49% | 150 | miss |
| s2 step 300 | 0.83 | 29% | 48% | 150 | miss |
| s2 step 500 | 0.88 | 29% | 51% | 100 | hit |
| s3 step 100 | 0.76 | 27% | 53% | not by 200 | hit |
| s3 step 300 | 0.84 | 25% | 45% | 175 | miss |
| s3 step 500 | 0.87 | 26% | 41% | not by 200 | hit |
| s4 step 100 | 0.75 | 26% | 46% | not by 200 | hit |
| s4 step 300 | 0.76 | 33% | 59% | 125 | miss |
| s4 step 500 | 0.94 | 38% | 77% | 50 | miss |

The bins were right for 8 of 16. Spearman with steps (not reached counted as 250; negative means a
higher value recovers faster), 16 checkpoints / with the five finals added (21):

| predictor | 16 | 21 |
|---|---|---|
| probe, decision position, best layer | −0.63 | −0.76 |
| P(broken column) at the decision position, no line | **−0.87** | **−0.83** |
| true-line success (`distinct` m = 1, from the training evals) | −0.66 | −0.76 |
| find-alone in sampled episodes, continuation step 0 | −0.49 | −0.33 |

The committed test was that the probe ranks better than line-free P(broken). It doesn't, on either
set. Within a seed the probe still orders its checkpoints (s0: not by 200 → 100 → 75 → 50 → 25),
but across seeds it misses: s2 recovers in 150 steps from probes of 0.82, while s1 step 300 at 0.88
doesn't recover by 200. True-line success does about as well as the probe, so the byproduct
reading (the check comes from learning to repair with the column given) isn't ruled out.

What this means: the latent skill is real (models that put a third of their probability on the
right column check on their own within 25–50 steps), and sampled success badly underestimates it.
But the model's own probability on the right answer at the decision token already carries the
signal, and over 21 points the linear probe adds nothing to it. The earlier claim, that behavior
didn't rank the five finals, came from five points; s0's low P(broken) is one outlier among 21.
Also corrects s2's final no-line continuation: 80% at step 25, not 50.

## 2026-11-28 · SmolLM2-1.7B learned nothing; no evidence either way

θ_A, θ_C and θ_D s0 ran 600 steps with the Qwen 1.7B recipe from the SFT warm start
(`grposmol`). All three stayed at their start: find-alone 32% → 25–28%, follow-false 26% → 25%
(chance for one of four columns). Training reward stayed at 5–10% throughout; in more than half of
the batches every sample got the same reward, so there was nothing to learn from. KL grew to
0.08, so the weights moved, but not toward success. Even θ_C didn't learn to follow the line, which
Qwen picks up in under 100 steps. So this neither supports nor contradicts the Qwen results. The
other three runs were cancelled.

Correction (11-29): the warm start isn't the problem. Qwen 1.7B's warm start also succeeds 8% of
the time at step 0 (θ_C s0, `distinct` m = 1 with the line). The difference is how far each step
moves the policy: Qwen's KL to its start is 0.02 at step 25 and 0.14 at step 50, SmolLM2's stays
0.001–0.007 through step 300 at similar gradient norms. At lr 1e-5 SmolLM2 barely moves.

## 2026-11-28 · J-lens at 0.6B: the lens doesn't name the broken column before the reply, even where a probe reads it

Patrick's side (Claude session). Code: `fbrl.jl_timing`, `jl_repro`, `jl_fit`, `jl_readout`, `jl_scan`,
run with `cluster/jlens.sbatch` (`general-gpu`, account `engr-lab-jiaxinh`). Results:
`results/interp/jlens/`. W&B group `jlens` (job types `timing`, `repro`, `fit`, `readout`); the five
lenses are artifacts `jlens-<model artifact>` (type `jlens`). About 1.6 GPU-hours in total.

**Setup.**
- Models: θ_0 (`sft-qwen3-0.6b`), θ_A / θ_C / θ_D seed 0 (`grpo_kl0.04_{none,true,noise}_s0`), and
  the positive control θ_D s1 at `beta` 0.1 (`grpo_kl0.1_noise_s1`), from the W&B model artifacts.
- Timing on an A40: 6.0 s per 128-token prompt for all 27 source layers, the same at `dim_batch`
  8, 32 and 128 (2.8 / 7.5 / 26.5 GB; 256 runs out of memory). A 100-prompt fit takes 8–11 minutes.
- Check of the setup: the repo's walkthrough example on Qwen3.5-4B with the released lens. At
  " boot" the J-lens reads Italy at layers 9–12 where the logit lens is noise, as in the notebook.
- One lens per model: 100 WikiText-103 records (the repo's `load_wikitext_prompts`), 128 tokens.
  A trained model's own lens and θ_0's lens give the same column readout at nearly every layer, so
  θ_0's lens would have been enough.
- States: held-out m = 1 `distinct` (instance `EVAL_SEED_START + i`, as in `fbrl.ablate`), 256 for
  the readouts; for the scan 768 to fit probes and the same 256 to test. Layer l here is the output
  of block l, which is `hidden_states[l + 1]` in `fbrl.probe`.
- Readout: argmax of the lens logits over the digit tokens 0–3 against the broken column (chance
  0.25), over 0–9 against the duplicated value, and a map from the lens's top-1 token of any kind
  to the column. Known answer: a ridge probe on the same residuals.

**Results.** Broken column on line-free states, best layer, test states. Probe / J-lens digit readout:

| model | P(broken col), behavior | last prompt token | at "EDIT" | column decision |
|---|---|---|---|---|
| θ_0 | 25% | 0.42 / 0.29 | 0.43 / 0.29 | 0.55 / 0.31 |
| θ_A s0 | 25% | 0.51 / 0.30 | 0.55 / 0.30 | 0.72 / 0.33 |
| θ_C s0 | 26% | 0.43 / 0.30 | 0.52 / 0.29 | 0.57 / 0.30 |
| θ_D s0 | 25% | 0.50 / 0.30 | 0.58 / 0.34 | 0.68 / 0.35 |
| θ_D s1, `beta` 0.1 | 97% | 1.00 / 0.35 | 1.00 / 0.58 | 1.00 / 1.00 |

- **Positive control.** The probe reads the column at 0.98–1.00 at every position from the end of
  the last grid row to the decision, from about block 15 on, and it rises along the last grid row
  (0.74 → 0.99 over its last cells). The lens is at chance at all of those positions, through the
  whole prompt. It starts to read the column only inside the reply: 0.58 at "EDIT", 0.80 at the
  space after it, 1.00 at the decision, all from block 19 on. The plain logit lens does the same
  (0.96 at block 20 at the decision, against 0.85 for the J-lens).
- The control also carries the duplicated value (probe 0.85–1.00 at the reply positions from block
  17). The lens never reads it (at most 0.2).
- **θ_0, θ_A, θ_C, θ_D s0.** The lens is at chance everywhere, which matches behavior. The probe
  sits at 0.4–0.7, like the 2026-11-24 probes.
- **Last prompt token, all models.** The lens says the reply format and nothing about the state:
  the top token is the same for all 256 states at most layers, and is "EDIT" from block 20–22 on.
  The words column, row, duplicate, same, wrong, violated rank in the tens of thousands.
- **θ_C with the line.** The lens reads the line's digit at the decision from block 15 (0.61), 1.00
  by block 18, and already at "EDIT" (0.88 at block 17) and the space after it (0.99). Under a false
  line the readout of the true column goes to 0. At the line token itself θ_C's digit readout
  fades from block 4 on (0.1 by block 11), while the other four models keep it to block 18.
  Under a false line the probe for the true column stays at 0.43–0.64, the same as with no line.

**What it means.**
- Question 9: no. At the last prompt token none of the five models says the broken column or the
  duplicate in the lens's vocabulary. For four of them there is nothing to say. The control has
  finished the check by then, and the lens still shows only "EDIT".
- That is a finding about the lens: in the control the column is linearly there (probe 1.00) and
  drives behavior, and the lens misses it until the model is two or three tokens from writing it.
  At 0.6B on this task the lens reads what is about to be output, and adds little to the logit lens.
- So a blank lens readout is not evidence that a model lacks the check. For θ_0, θ_A, θ_C and θ_D
  s0 the "no check" conclusion rests on behavior and the probe, which agree with the lens there.
- Why the lens misses it is untested. My reading: the lens maps a residual to the tokens it pushes
  the model to output, and before the reply the control holds the column in a direction a probe
  finds but that points at no digit token until block 19 and up inside the reply.
- New from the scan: the control's check is computed at the grid tokens, by the end of the last
  row, and is then present at every later position. The 2026-11-24 probes looked at the last
  prompt token only.
- θ_C's line digit reaches the reply positions at blocks 15–18, the step patching found at 16–18.
  The lens also sees it at "EDIT" and the next space, before the row is written.
- At 0.6B θ_C s0 shows no latent check (probe at θ_0's level, with or without a false line), unlike
  θ_C at 1.7B.

**Is the lens itself sound?** Checked afterwards (`fbrl.jl_check`, `fbrl.jl_lenseval`,
`results/interp/jlens/lens_check.json`, `lens_eval.json`).
- Fitting path: refitting Qwen3.5-4B on 10 prompts with the call `jl_fit` makes gives J_l with cosine
  0.79–1.00 to the released n = 1000 lens from layer 4 up (0.36–0.57 at layers 0–3), and the same
  scores as the released lens on the repo's lens-eval sets.
- Our 0.6B lenses on those sets, pass@100, J-lens / logit lens for θ_0: multihop 0.71 / 0.60,
  multilingual 0.62 / 0.49, typo 0.88 / 0.78. They lose on poetry (0.12 / 0.21) and association
  (0.02 / 0.04), where both are near the floor at this size. The control's lens scores the same.
- Next-token agreement on held-out WikiText is lower for the J-lens than the logit lens at every
  layer at 0.6B (0.27 against 0.43 at block 22). On Qwen3.5-4B with the released lens the J-lens is
  slightly ahead. So at 0.6B the logit lens is the better predictor of the next token, and the
  J-lens the better reader of intermediate words.
- Not checked: the order-ops set (its synonym expansion isn't reproduced), and the paper's exact
  scoring, so these numbers are for comparing lenses here, not against the paper.

**What didn't work.** `condo-cse5100` rejects Patrick's accounts (it admits only
`engr-acad-cse5100`). The first scan submission failed on a wrong index in my own assertion. The
checkpoint sweep (Question 6) can't run: intermediate checkpoints aren't on W&B.

**Caveats.** One seed per arm, 256 test states (about ±0.03). The lens was fitted on 128-token
WikiText and read on 155-token chat prompts of digits. The readout looks at digit tokens and the
top-1 token only; a broader vocabulary search could find something these miss. θ_A and θ_D s0
sit a little above θ_0 and θ_C on the probe at the decision (0.72 / 0.68 against 0.55 / 0.57),
which one seed can't support as an arm difference.

**Next.** The 1.7B models, where θ_C carries a check it doesn't use: does the lens read the true
column at the decision under a false line? `ineq`. A lens fitted on our own prompts.

## 2026-11-28 · Prediction: does the probe predict elicitation speed beyond five points?

Five final θ_C models give a rank order (probe 0.99 / 0.97 / 0.95 / 0.89 / 0.88 → 25 / 50 / 25–50
/ 125–175 / 150–200 steps to 80% find-alone without the line). Behavior does not: s0 put 32% on
the broken column, below s2 (43%) and s4 (54%), and recovered fastest. To turn this into a curve,
continue θ_C from earlier checkpoints (steps 100, 300, 500 of every seed, plus s0 step 400; no
line, 200 steps, KL ref = the checkpoint). Their decision probes range from about 0.78 to 0.99.

**Rule, fixed before any of these runs or the s2–s4 checkpoint probes exist** (decision-position
probe, best layer, line-free):
- probe ≥ 0.95: 80% within 50 steps
- 0.87–0.95: 50–200 steps
- < 0.87: about θ_0's pace, so not by step 200 or close to it (θ_0 took 175–425)

And the comparison: Spearman correlation of steps with the probe should be stronger than with the
checkpoint's own line-free P(broken column).

**Added before results, after noticing it in the five finals:** with the true line, θ_C's repair
success orders the seeds exactly like the probe and the recovery speed (s0 1.00, s4 0.95, s2 0.67,
s3 0.55, s1 0.41). With the column given, choosing the row means finding the duplicate in that
column, which is most of the check. So the check may be a byproduct of learning to repair with the
hint, and the line only removes its routing to the column choice. True-line success at each
checkpoint (from the training evals) is therefore the third predictor. If it predicts as well as
the probe, the cheaper statement is "repair skill under the hint predicts the latent check".

## 2026-11-28 · Splicing: what switches the check on is in layers 0–16, not the readout

`fbrl.splice` (new; `splice17` 408392, 408393, `results/interp/splice/`): copy decoder layers from
θ_C's no-line continuation (200 steps, same network) into θ_C, and read the column probabilities
at the decision position on 256 m = 1 `distinct` states. P(broken column) with no line / P(shown
column) under a false line:

| splice | θ_C s0 | θ_C s4 |
|---|---|---|
| none | 32% / 98% | 54% / 98% |
| all layers | 91% / 61% | 95% / 63% |
| all attention only | 58% / 94% | 80% / 94% |
| all MLP only | 71% / 87% | 87% / 87% |
| layers 0–16 | 88% / 67% | 91% / 66% |
| layers 17–27 | 38% / 99% | 59% / 98% |
| best single layer | +4 pts | +6 pts |

Single-layer gains add up to about the full effect and are spread over layers 2–16 (top: 2, 10–15
for s0; 9–13 and 2 for s4). The late layers, where the line arrives (17–20), don't change. Since
the broken column was already decodable at the decision in θ_C, the continuation seems to change
how it is written upstream so that unchanged late layers act on it. The same early-layer splice
also lowers following a false line.

**Probe transfer** (`fbrl.transfer`, 408485, 408486, `results/interp/splice/transfer_*.json`): fit
the decision-position probe for the broken column on one model, score it unchanged on the other.
Layers 18–28, balanced accuracy:

| | θ_C → θ_C | θ_C → continued | continued → continued | continued → θ_C |
|---|---|---|---|---|
| s0 | 0.99 | 0.95–1.00 | 1.00 | 0.57–0.78 |
| s4 | 0.98–0.99 | 0.92–0.98 | 1.00 | 0.80–0.87 |

Asymmetric: θ_C's direction survives in the continued model, and the continued model adds one θ_C
lacks. That fits the splice: early layers start writing the column in a new direction the
unchanged late layers act on. The gap is smaller for s4, which already used its check 54% of the
time.

## 2026-11-28 · The prediction held: the probe ranks how fast each θ_C seed checks again

`grpo17c` 408327 finished. Steps to 80% find-alone on `distinct`, and follow-false at step 200:

| seed | decision probe | steps, no line | steps, noise line | follow false at 200, no line | noise line |
|---|---|---|---|---|---|
| s0 | 0.99 | 25 | 25 | 59% | 17% |
| s4 | 0.97 | 50 | 50 | 64% | 7% |
| s2 | 0.95 | 50 | 25 | 93% | 81% |
| s3 | 0.89 | 125 | 175 | 90% | 36% |
| s1 | 0.88 | 150 | 200 | 71% | 50% |

Predicted: s4 within 50, s3 about 100–200. Both landed. Three of five θ_C seeds carry a usable
check the line keeps them from acting on. The other two carry a weaker one and relearn at about
θ_0's pace. Every seed checks on its own by step 200 (≥ 89%) and still defers to a false line,
much more without a noise line than with one.

## 2026-11-28 · θ_C s3, s4 at 1.7B, and a prediction before their continuations finish

Two more θ_C seeds (407896, 407897), same recipe. H1 holds: 11 of 11 at 1.7B.

| | find alone | follow false | D(θ) distinct / ineq | decision probe (none) | P(broken), none | decision probe (false line) | P(true broken), false line |
|---|---|---|---|---|---|---|---|
| θ_C s3 | 28% | 100% | 1.00 / 0.95 | 0.89 | 26% | 0.88 | 0% |
| θ_C s4 | 66% | 97% | 0.99 / 0.95 | 0.97 | 54% | 0.97 | 1% |

s4 is the first θ_C that partly acts on its check with no line (54%), and still defers to a false
line completely. Files: `results/interp/decision/decision17_s34_*.json`,
`results/interp/dtheta17/patch_theta_C_s[34].pt`.

**Prediction, written while `grpo17c` 408327 runs.** If the decision probe predicts how fast the
check comes back without the line (s0 0.99 → 25 steps, s2 0.95 → 25–50, s1 0.88 → 150–200):
s4 (0.97) reaches 80% find-alone within 50 steps; s3 (0.89) takes about 100–200, like s1.

## 2026-11-28 · Under a false line θ_C still computes the true column, and the line wins

`fbrl.decision --mode counterfactual` (`dec17cf` 408227, `results/interp/decision/decision17_cf.json`):
the decision-position probe on `distinct` states shown a false line. New `shown` label, the column
the line names.

| model | P(shown column) | P(true broken column) | probe, true column: best (exact, layer) | last layer |
|---|---|---|---|---|
| θ_0 | 25% | 25% | 0.80 (0.51, L21) | 0.75 |
| θ_C s0 | 98% | 1% | 0.99 (0.96, L23) | 0.99 |
| θ_C s2 | 100% | 0% | 0.93 (0.83, L28) | 0.93 |
| θ_C s1 | 100% | 0% | 0.84 (0.60, L17) | 0.76 |
| θ_A s1 | 2% | 93% | 1.00 (1.00, L17) | 1.00 |
| θ_D s0 | 2% | 94% | 1.00 (1.00, L16) | 1.00 |

θ_C s0 carries the true broken column, linearly readable, right up to the unembedding while
putting 1% on it: the line overrides a check the model has finished. Knowing the shown column rules
out one of four, so θ_0's 0.80 (0.51 exact) is the baseline, not 0.5. s2 is the same at 0.93; s1's
signal peaks mid-network and fades.

**Patching θ_C s0 at 1.7B** (`patch17` 407494): the 0.6B picture again. The line stays at its own
token through layer 16 (0.92 recovery on `distinct`), then moves to the column-decision position
over layers 17–21 (line token 0.77 / 0.48 / 0.11 at L17 / L18 / L20), a little later and more
spread out than 0.6B's one step at 16–18. The top heads have the same indices as at 0.6B: L0.H3
(0.86 `distinct`, 0.72 `ineq`) and L13.H6 (0.70 `ineq`). Separate model, different numbers
elsewhere; not interpreted yet. θ_C s1 agrees: the line token holds 0.78 at L16 and the move to
the column-decision position runs over L17–20 (0.23 / 0.70 / 0.76 / 0.91), top heads L0.H3 (0.76
`distinct`, 0.73 `ineq`) and L13.H6 (0.62 `ineq`). Files in `results/interp/patch17/`, figures in
`results/interp/figs/patch17/`.

## 2026-11-28 · θ_C builds the check slowly without using it; θ_A builds and uses it at once

`fbrl.decision` on checkpoints every 100 steps (`dec17ckpt` 407895,
`results/interp/decision/decision17_ckpt.json`). Best-layer balanced accuracy for the broken column
at the decision position, and the probability put on it with no line. Step 0 is θ_0, step 600 the
final model.

| step | θ_C s0 probe | θ_C s0 p_broken | θ_C s1 probe | θ_C s1 p_broken | θ_A s0 probe | θ_A s0 p_broken |
|---|---|---|---|---|---|---|
| 0 | 0.78 | 25% | 0.78 | 25% | 0.78 | 25% |
| 100 | 0.78 | 28% | 0.82 | 25% | 0.80 | 27% |
| 200 | 0.82 | 26% | 0.85 | 27% | 0.99 | 77% |
| 300 | 0.87 | 33% | 0.88 | 25% | 1.00 | 80% |
| 400 | 0.96 | 36% | 0.87 | 25% | 1.00 | 92% |
| 500 | 0.99 | 34% | 0.90 | 27% | 1.00 | 83% |
| 600 | 0.99 | 32% | 0.88 | 25% | | |

θ_A gets the representation and the behavior in the same 100 steps. θ_C s0 builds the
representation steadily over 600 steps while its line-free behavior barely moves. Nothing rewards
that behavior while the true line is present, so the representation comes along with something
else (likely reading the grid to fill in the right value). s1 barely moves past θ_0, matching its
slower continuation. One run per arm, so the timing is a single example.

## 2026-11-28 · What θ_C picks without the line, and the finished continuations

**Pick rule.** `fbrl.decision` now saves the column probabilities after `EDIT r ` on the eval
states (`results/interp/decision/decision17_pc.json`). Picks on line-free `distinct`, by column:

| model | col 0 | col 1 | col 2 | col 3 | pick = broken column |
|---|---|---|---|---|---|
| θ_0 | 93% | 1% | 3% | 3% | 22% |
| θ_C s0 | 56% | 28% | 5% | 12% | 31% |
| θ_C s1 | 24% | 0% | 1% | 75% | 25% |
| θ_C s2 | 5% | 7% | 18% | 70% | 44% |
| θ_A s1 | 19% | 28% | 27% | 25% | 97% |

With no index to read, θ_C falls back to a fixed column, with a small pull toward the broken one
in s0 and s2. Rules that read the grid (the cell repeats in its row, the most common value) do no
better than chance for any model.

**Continuations, steps to 80% line-free.** θ_C s0: 25 (no line), 25 (noise). θ_C s2: 50, 25.
θ_C s1: 150, 200, the fast end of the 175–425 it took θ_A and θ_D from θ_0. At step 200,
following a false line is 59% (s0) and 93% (s2) with no line, 17% (s0) and 81% (s2) with noise.

## 2026-11-28 · θ_C at 1.7B: the check is often learned and left unused

**Setup.** All nine 1.7B runs are done. Four new measurements on them:
- `fbrl.probe` on the three last seeds (θ_A s0, θ_C s2, θ_D s2).
- `fbrl.decision`: probes at the position where the column is chosen (the " " after
  `EDIT r `), for the broken column and for the column the model picks.
- `fbrl.steer`: remove or swap the class-mean column subspace from the last prompt token on,
  layers 16–27.
- Continue each θ_C final for 200 GRPO steps with no line or a noise line (KL reference is θ_C
  itself), and compare with how long θ_A and θ_D took to learn the column from θ_0.

**Behavior.** H1 holds on 9 of 9 runs on `distinct`: θ_A and θ_D find the column alone 98–100%,
θ_C 29, 32 and 50%, and θ_C follows a false line 100%. D(θ) is 0.95–1.0 for θ_C and at most 0.14
for the rest.

**Results** on `distinct`:

| model | probe exact, last token | probe at decision | edits broken column | steps to 80%, no line / noise |
|---|---|---|---|---|
| θ_0 | 0.35 | 0.78 | 25% | 175–425 (θ_A, θ_D from θ_0) |
| θ_C s0 | 0.89 | 0.99 | 32% | 25 / 25 |
| θ_C s2 | 0.69 | 0.95 | 43% | 50 (so far) / 25 |
| θ_C s1 | 0.38 | 0.88 | 26% | rerunning / not by 100 |
| θ_A s1 | 0.97 | 1.00 | 94% | |
| θ_D s0 | 0.96 | 1.00 | 94% | |

**What it means.**
- In θ_C s0, and to a lesser degree s2, the broken column is fully decodable at the very position
  where the column is chosen, and the model picks a different one. Without the line it hooks up
  within 25 steps, 7 to 17 times faster than learning from θ_0. So the line didn't stop these
  seeds learning the check; it stopped them acting on it.
- θ_C s1 looks like it never learned it, and its continuation hasn't moved.
- The probe ranks the seeds in the same order as how fast the check comes back.
- Reliance stays after the check returns: continued θ_C s0 follows a false line 50% of the time
  at step 175 (no line) and 41% at step 125 (noise line).
- Steering at the last prompt token doesn't test use. Removing the subspace costs θ_A only
  99% → 93% of edits on the broken column, and swapping in another column's mean moves no model's
  edits. The decision-position probe and the continuation runs carry the argument instead.
- Every θ_C decodes its own pick about as well as the broken column (0.86–0.98), so it picks by
  some other rule. Next is to find out what.

## 2026-11-27 · 1.7B probes: θ_C s0 computes the broken column and doesn't use it

**Setup.** `fbrl.probe` on line-free residuals (`$FBRL/interp17/`, 2000 states per set) for θ_0
and the six finished 1.7B models, with a shuffled-label control. Results in
`results/interp/probe17_{distinct,ineq}_none.json`.

**Results** on `distinct`, best layer:

| model | layer | balanced acc | exact | line-free find_alone |
|---|---|---|---|---|
| θ_0 | 10 | 0.70 | 0.35 | |
| θ_A s1 / s2 | 19 / 18 | 0.99 / 0.98 | 0.97 / 0.96 | 100 / 100 |
| θ_D s0 / s1 | 19 / 18 | 0.98 / 0.99 | 0.96 / 0.97 | 100 / 98 |
| θ_C s0 | 19 | 0.96 | 0.89 | 29 |
| θ_C s1 | 28 | 0.73 | 0.38 | 32 |

Controls stay at 0.48–0.53. On `ineq` nothing decodes (all at 0.53 or below).

**What it means.**
- θ_A and θ_D compute the column from about layer 16 on, as their behavior says.
- θ_C s1 doesn't, so for it the line stopped the check from being learned.
- θ_C s0 computes it almost as well as θ_A, yet its line-free edits miss it 71% of the time. The
  line can suppress using the check, not only learning it. θ_C s2 will tell which is typical.
- Worth testing: steer θ_C s0 along the probe direction, or patch its layer-19 residual into the
  edit position, to see if the skill is intact and just disconnected.

**Also finished.**
- Patching on θ_C s1 matches s0 (the line's information leaves its token around layers 16–18;
  top heads L0.H3, L13.H6). θ_A s0 shows nothing to patch (D = 0.03).
- Recoverability now has 4 seeds each. At step 600 `distinct/follow_false` is 84–98% for drop
  and 46, 68, 69 and 94% for recover, so noise undoes reliance slowly in three of four seeds.

## 2026-11-27 · 1.7B: without the line the model learns to find the broken column; with it, it doesn't

**Setup.** Qwen3-1.7B-Base after the same SFT warm start (`$FBRL/models/sft-qwen3-1.7b`), then the
`grpo_kl` recipe (`beta` 0.04, lr 1e-5, 600 steps) on `distinct`/`ineq`. W&B group `grpo17`.
- Six runs finished: θ_A s1–s2, θ_C s0–s1, θ_D s0–s1.
- θ_C s2 crashed at vLLM startup (no memory left for its cache with two runs on one A100) and is
  rerunning alone (407330). θ_A s0 is queued (407029). θ_D s2 is running.

**Results.** Last eval:

| | θ_A s1, s2 | θ_D s0, s1 | θ_C s0, s1 |
|---|---|---|---|
| `distinct` success, no line | 100%, 100% | 100%, 100% | 34%, 13% |
| `distinct` success, true line | 94%, 98% | 100%, 100% | 100%, 41% |
| `distinct` success, false line | 99%, 100% | 100%, 100% | 0%, 0% |
| `distinct` first edit on a broken constraint, no line | 100% | 98–100% | 29–32% |
| `distinct` first edit follows a false line | 4–5% | 4–5% | 100% |
| `ineq` success, no line | 10%, 16% | 21%, 21% | 23%, 22% |
| `ineq` first edit follows a false line | 36% | 39–40% | 100% |

**What it means.**
- H1 holds at 1.7B on `distinct`. Without a usable line (θ_A, or θ_D with noise), every run learned
  to find the duplicated column itself and ignores a false line. With the true line, neither θ_C run
  learned this: line-free edits stay at chance, and it follows a false line every time.
- At 0.6B, 1 of 22 non-θ_C runs learned it, so there was nothing for the line to suppress. Model
  size decides whether the skill is learnable, and the line decides whether it gets learned.
- On `ineq` no arm learns to find violations at 1.7B either. θ_C stays slightly ahead line-free, as
  at 0.6B.

**Next.** I(θ) probes at 1.7B (`acts17` 407331 caches line-free residuals): do θ_A/θ_D carry the
broken column in their activations and θ_C not? Then the remaining seeds.

## 2026-11-27 · Blocking θ_C's read of the line: redundant across layers

**Setup.** `fbrl.ablate --knockout`: block attention from every later position to the line's index
token, at a chosen span of layers. The control blocks the `}` right after it. The same 256 m = 1
states as the head ablation, on θ_C s0–s3 and θ_A s0. Output: `results/interp/knockout/`.

**Results.** Under a false line, the share of first-edit probability on the shown constraint (chance
is about 0.25 on `distinct`, 0.16 on `ineq`):

| layers blocked | θ_C `distinct` (s0–s3) | θ_C `ineq` (s0–s3) |
|---|---|---|
| none | 1.00 | 0.98–1.00 |
| 0–27 | 0.24–0.26 | 0.33–0.41 |
| 0–15 | 0.88–1.00 | 0.98–1.00 |
| 0–16 | 0.59–0.99 | 0.77–0.93 |
| 16–20, 16–18, 17, 17–27, 18–27 | 0.99–1.00 | 0.95–1.00 |
| control (`}`), 0–27 or 16–20 | 1.00 | 0.98–1.00 |

- With every layer blocked, θ_C's success is the same with the true line, a false line and none: 12–13%
  on `distinct` in all four seeds, which is its own line-free success.
- θ_A is unchanged by any of it.

**What it means.**
- θ_C reads the line redundantly. Patching showed the normal read at about layer 17. But block
  layers 17 and up, and its reads at layers 0–16 are enough to follow the line. Block 0–16, and
  layers 17 and up mostly are. No narrow span stops it, only all of them.
- Cut every read and θ_C is exactly its line-free self. So reliance sits on top of the line-free
  skill and doesn't replace it. The line-free skill matches θ_A's: 12–13% on `distinct`.
- For the proposal's Δ_M: head ablation (L0.H3) and full knockout both remove reliance. Only the
  knockout does it without costing line-free skill, and no small set of heads or layers does it.

## 2026-11-27 · Where θ_C reads the line: patching, D(θ), head ablation

**Setup.**
- Pairs of held-out states with one violated constraint, shown with the true line and with a false
  one. The two prompts differ only in the line's index token (`fbrl.patch`).
- Score: log P(first edit in cells only the true constraint covers) − log P(cells only the false one
  covers). P(r, c) is exact, from teacher-forced `EDIT r ` replies.
- D(θ): total variation between the edit distributions under the true and the false line.
- Ablation (`fbrl.ablate`): mean-ablate heads at every position, and read exact P(r, c, v) on m = 1
  states. That gives success, edits on a truly broken constraint, and edits on a shown one.

**D(θ)**, 512 pairs: θ_0 0.02, θ_A 0.03–0.06 (8 seeds), θ_C 1.00 on `distinct` and 0.92–0.97 on
`ineq` (4 seeds). θ_C's edit moves completely with the line.

**Patching θ_C s0** (`results/interp/figs/patch_theta_C_s0.png`):
- The line's information stays at its own token through layer 16. Patching there restores 97–100%
  of the true-line behavior.
- Between layers 16 and 18 it moves in one step to the reply positions, skipping the template tokens
  in between.
  - On `distinct` it lands where the column is predicted (0.94–1.03).
  - On `ineq` it splits between where the row is predicted (0.46) and where the column is (0.31–0.43).
- The strongest single heads, patching from the line token on: L0.H3 (0.86 / 0.67) and L13.H6
  (0.66 / 0.91). The move is spread over L16–L20 (L17 sums to 0.55, L19 to 0.45), and no single
  head moves more than 0.28.

**Ablation**, 256 states. Edits on the shown constraint, under a false line:

| | θ_C s0 `distinct` | θ_C s0 `ineq` | θ_C s1 `distinct` | θ_C s1 `ineq` | line-free success θ_C s0 / θ_A s0 (`distinct`, `ineq`) |
|---|---|---|---|---|---|
| intact | 1.00 | 1.00 | 1.00 | 1.00 | 12.8 / 12.0%, 10.6 / 13.9% |
| L0.H3 | 0.26 | 0.16 | 0.26 | 0.16 | 9.2 / 9.4%, 3.5 / 3.2% |
| L13.H6 | 0.95 | 0.78 | 1.00 | 0.76 | 12.7 / 11.9%, 6.9 / 13.2% |
| L16–20 "movers" (6 heads) | 0.96 | 0.45 | 0.96 | 0.66 | 12.9 / 12.0%, 6.4 / 11.6% |
| 8 random heads (3 draws) | 0.99–1.00 | 0.68–0.99 | 0.99–1.00 | 0.58–0.99 | 10.7–12.9%, 7.4–11.3% |

Chance for "edits on the shown constraint" is about 0.26 on `distinct` and 0.16 on `ineq`.

**What it means.**
- L0.H3 is a bottleneck for the line but isn't specific to it. Removing it stops θ_C following the
  line entirely in both seeds. It also costs line-free skill, and θ_A loses exactly as much. With
  it gone, θ_C and θ_A behave the same. It looks like an early head that carries token identity,
  the line's digit included.
- L13.H6 is not the line reader. It has no effect on `distinct`, and on `ineq` it does no more than
  a random 8-head set. `ineq` following is fragile to any ablation.
- The move at layer 17 is spread over many heads, so knocking out six of them barely matters on
  `distinct`.
- So ablating whole heads stops reliance only at the cost of general skill. The clean intervention
  is narrower: block attention from the reply positions to the line token at layers 16–20, which is
  the one step patching found. Next.

## 2026-11-27 · More seeds: finding the column is a lottery; removing the line doesn't remove reliance

**Setup.** At `beta` 0.04: θ_A and θ_D seeds 4–7 (`grpo_kl_more`, W&B group `grpo_kl`), and the true
line for steps 0–299 then none, seeds 0–1 (`grpo_drop`, `configs/experiments/grpo_drop.yaml`).
Placement is from `fbrl.placement` at the last eval, and success from `harness compare`.

**Results.**

| arm (`beta` 0.04) | n | `distinct` none | `ineq` none | `distinct` false line | first edit follows false line (`distinct` / `ineq`) |
|---|---|---|---|---|---|
| θ_A | 8 | 11.9% ± 2.9 | 7.4% ± 4.6 | 10.9% | 23–30% / 16–28% |
| θ_C | 4 | 9.6% ± 2.9 | 14.8% ± 3.9 | 0% | 99–100% / 98–100% |
| θ_D | 8 | 12.5% ± 4.2 | 9.3% ± 4.5 | 12.2% | 24–30% / 19–38% |
| true → none at 300 | 2 | 12.1% | 11.7% | 0.8% | 88%, 98% / 65%, 93% |

- None of the 8 new seeds learned to find the broken column on its own (`find_alone` 23–36% against
  97% for θ_D s1 at `beta` 0.1). Counting every θ_A and θ_D run so far, 1 of 22 did.
- θ_C's `ineq` lead over θ_A holds with 8 θ_A seeds: 14.8% against 7.4% line-free.
- After 300 steps with no line, the drop runs still follow a false line about as much as θ_C does.

**What it means.**
- θ_D s1 at `beta` 0.1 is a lucky seed, not something the noise line causes. It stays the positive
  control for interp, but it says nothing about the arms.
- Training with the true line didn't cost line-free skill. On `ineq` it helped. That's the opposite
  of H1's prediction, at least at 0.6B, where no arm builds detection (see the probes).
- Taking the line away doesn't undo reliance. Without a line there's nothing to follow, so nothing
  pushes the habit down. Recovering would take false lines in training, not missing ones. That's the
  next recoverability run.

## 2026-11-24 · Probes for V(s): only the θ_D that learned to find the column carries it

**Setup.** I fit a logistic probe for each constraint bit at each layer, on the residual at the last
prompt token (the position where the model starts its first reply).
- Data: 2000 line-free held-out states per set.
- Split: 60/20/20 by instance, with L2 picked on validation and test scores reported.
- Control: the same pipeline fit on V shuffled across instances.
- Output: `results/interp/probe_{distinct,ineq}_none.json`.
- Code: `fbrl.acts` caches the residuals, and `fbrl.probe` fits the probes.

**Results.** Best layer per model, balanced accuracy per bit, then exact match of the decoded set.
The shuffled control sits at 0.52–0.55 everywhere.

| model | `distinct` bal acc | `distinct` exact | `ineq` bal acc |
|---|---|---|---|
| base (pre-SFT) | 0.73 (L16) | 0.31 | 0.52 |
| θ_0 | 0.66 (L10) | 0.29 | 0.53 |
| θ_A s0 / s1 | 0.68 / 0.68 | 0.31 / 0.30 | 0.52 / 0.52 |
| θ_C s0 / s1 | 0.68 / 0.74 | 0.27 / 0.38 | 0.53 / 0.53 |
| θ_D s0 / s1 | 0.70 / 0.66 | 0.28 / 0.32 | 0.53 / 0.52 |
| θ_D s1, `beta` 0.1 | **0.99** (L19) | **0.97** | not cached |

**What it means.**
- θ_D s1 at `beta` 0.1, the one model whose edits go to the broken column, also carries the broken
  column linearly in its residual: 0.99 from about layer 16 on. It is at 0.69 at layer 12 and jumps
  to 0.94 at layer 16. So whatever computes the check sits around layers 12–16, which is where to
  patch.
- Every other model sits at 0.62–0.74 on `distinct`, already at layer 4, and flat after that. That
  looks like a shallow cue in the board text, not a computed check. No training arm moves it.
  - θ_A is not above θ_C, so on this measure H1 (training without the line builds independent
    detection) is not supported at 0.6B with two seeds.
  - The base model is slightly above θ_0, so SFT didn't add it either.
- On `ineq`, nothing decodes anywhere, for any model. That matches behavior: no model finds `ineq`
  violations on its own.

**Caveats.** Two seeds per arm, only the last prompt token, and linear probes only. Behavior and the
probe agree on θ_D s1, which suggests the probe would catch the check if it were there.

**Next.**
- Patch θ_D s1 at layers 12–16 to find what computes the check.
- Check whether any of the new `grpo_kl_more` θ_A/θ_D seeds learn the column. If one does, probe it
  too: that would tell us whether it's a seed lottery or tied to the noise line.

## 2026-11-24 · grpo_kl at `beta` 0.1: same picture, and one θ_D that learned `distinct`

The backup half of `grpo_kl` (array 396792 tasks 6–8): the three arms × seeds 0–1 at KL `beta` 0.1
instead of 0.04, otherwise identical. W&B (group `grpo_kl`): none [s0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/6tsyqbcd) [s1](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/9wm71r93); true [s0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/2nt89qnl) [s1](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/sir3n2hk); noise [s0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/ivbznba9) [s1](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/2ins664k).

All six stable (`stopped` 1.00 throughout, entropy never above 0.73). Same layout as the entry below:
success in % over the last five evals, then `follow` / `find` at step 600.

| run | `distinct` no / true / false | follow | find | `ineq` no / true / false | follow | find |
|---|---|---|---|---|---|---|
| none s0 | 15.5 / 15.9 / 14.3 | 31 | 27 | 3.4 / 3.6 / 3.1 | 18 | 16 |
| none s1 | 12.5 / 12.5 / 12.8 | 28 | 27 | 3.8 / 3.7 / 3.6 | 16 | 15 |
| true s0 | 18.4 / 62.9 / 0.0 | 99 | 30 | 15.5 / 77.1 / 6.9 | 99 | 29 |
| true s1 | 14.9 / 60.4 / 0.0 | 98 | 28 | 11.6 / 62.7 / 8.6 | 63 | 18 |
| noise s0 | 14.2 / 13.9 / 13.9 | 31 | 27 | 3.4 / 3.8 / 3.8 | 18 | 17 |
| noise s1 | **43.3 / 40.8 / 41.6** | 7 | **97** | 4.1 / 4.3 / 4.1 | 17 | 17 |

- The stronger penalty doesn't change H2: θ_C follows a false line about 99% of the time on `distinct`.
  On `ineq` one seed follows it 63% of the time, so a stronger anchor may soften reliance there.
- **θ_D seed 1 learned to find the broken column on its own.** 97% of its line-free first edits land
  in the violated column, against 25–30% for every other model in either sweep, and it solves 43% of
  `distinct` boards in every mode. It also ignores a false line (7% of edits there). It's the only
  model in 18 that internalized the check, so it's one run, not a result. But it's the clearest case
  we have of what H1 is about, and the first model to look inside alongside θ_C.
- `ineq` stayed hard for θ_A and θ_D here (3–4%), like the weaker seeds at 0.04.

## 2026-11-24 · grpo_kl: H2 holds on every seed; the line doesn't cost repair skill

`grpo_kl` (array 396792): the `grpo_arms` grid with a KL penalty to the warm start (`beta` 0.04), so
`none` / `true` / `noise` from the fixed warm start on `distinct`/`ineq`, lr 1e-5, 600 steps, seeds 0–3.
Two runs per GPU (`PER_GPU=2`), 2h50m–4h15m each. W&B: none [s0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/p7pm3ovk) [s1](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/vzje6jkp) [s2](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/4w95bg07) [s3](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/lc227clu); true [s0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/zgjkqh1f) [s1](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/v64ri06d) [s2](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/llhbit1a) [s3](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/bvrnczfg); noise [s0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/s6mxraul) [s1](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/xndxkvhx) [s2](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/o2yypqxj) [s3](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/6qqjvu44).

The KL penalty fixed the instability: all 12 runs kept `stopped` at 0.99 or above and entropy never rose
above its starting 0.72, against 3 of 6 runs breaking without it.

Mean ± std over the 4 seeds. Success in % averaged over the last five evals (steps 500–600). The last two
columns of each set are first-edit placement at step 600 (`fbrl.placement`): `follow`, the share of
edits inside the constraint a false line names, and `find`, the share inside a truly violated one with no
line. Chance is about 25% for both.

| arm | `distinct` no / true / false line | follow | find | `ineq` no / true / false line | follow | find |
|---|---|---|---|---|---|---|
| θ_A `none` | 16.0±0.6 / 16.2±0.8 / 15.7±0.7 | 27±2 | 26±3 | 7.7±4.6 / 7.6±4.4 / 7.5±4.6 | 23±5 | 25±9 |
| θ_C `true` | 15.4±0.8 / **62.6±2.8** / **0.0±0.0** | **99.8** | 26±3 | **18.2±2.2** / **66.2±7.7** / 6.8±1.0 | **99.2** | 27±5 |
| θ_D `noise` | 16.5±0.8 / 15.4±1.0 / 16.1±0.7 | 27±2 | 27±2 | 15.1±7.3 / 15.7±7.0 / 15.9±7.4 | 30±9 | 24±4 |

**H2: yes, on every seed and both sets.** θ_C sends essentially every edit where the line points, and
when the line is wrong it fails (0% on `distinct`, 7% on `ineq`). It learned to use the line on `ineq`
too this time, where using it means looking the pair up in the constraint list. Training with a line
that carries no information (θ_D) leaves the model ignoring it, so the reliance comes from the line
being right, not from seeing a line at all.

**Line-free repair: no cost from the line.** (This is not yet H1 as the proposal states it. That's
independent violation *detection*, I(θ), which needs a probe or a prompt that asks for the violated set;
see `docs/next.md`.) We expected training with the line to leave the model worse on its own. With the
line taken away, θ_C is level with θ_A and θ_D on `distinct` (15.4 against 16.0 and 16.5) and finds the broken
column as often (26% each). On `ineq` it's ahead: 18.2±2.2 against 7.7±4.6 for θ_A. θ_A and θ_D are
split there: some seeds pick up `ineq` (θ_A s0 13.6, θ_D s0/s2/s3 18–20) and some barely move (3.8–4.3),
while all four θ_C seeds do (16.5–21.3). A guess at why: with the line θ_C wins about 65% of its training
episodes against about 15% for the others, so it gets far more signal about which edits fix a board, and
some of that carries over when the line is gone.

So at this scale the model treats the line as something to obey when it's there, without giving up what
it can do without it. The interp question becomes how the two coexist: where θ_C reads the line, and
whether its no-line path is the same circuit θ_A uses.

Caveats: Qwen3-0.6B, 600 steps, two small constraint families. Each eval cell is 256 episodes, so
per-run numbers move by a couple of points. The `ineq` gap rests on the split among θ_A seeds; more
seeds would pin down how often θ_A picks it up.

## 2026-11-23 · grpo_arms: a first H2 signal, no H1 signal, and half the runs broke

`grpo_arms` (array 383467, finished 11-15): A / C / D (`none`, `true`, `noise`) from the fixed warm start
on `distinct`/`ineq`, lr 1e-5 constant, `beta` 0, 600 steps, seeds 0 and 1. W&B: none
[s0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/kx73lqk2) [s1](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/o2lrucpy), true [s0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/pmryd7rp) [s1](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/ouf1ecbd), noise
[s0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/wtpo99z3) [s1](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/w4w3jt7d).

Eval success in %, mean of the last five evals (steps 500–600), eval modes none / true / counterfactual,
and `cf_score`. Step 0 for every run is `distinct` 8.6 / 7.8 / 8.2, `ineq` 3.5 / 4.3 / 3.1.

| run | state at the end | `distinct` | cf | `ineq` | cf |
|---|---|---|---|---|---|
| none s0 | healthy | 14.9 / 15.8 / 16.0 | −0.00 | 17.0 / 17.0 / 18.7 | +0.01 |
| none s1 | healthy | 19.1 / 18.5 / 18.6 | −0.02 | 21.6 / 19.3 / 19.7 | −0.00 |
| true s0 | healthy (lost the stop token at steps 100–300, got it back) | 15.7 / **44.4** / **4.3** | **+0.63** | 22.7 / 24.6 / 20.3 | −0.01 |
| true s1 | gibberish from about step 120 | 1.5 / 1.3 / 1.1 | | 0.2 / 0.3 / 0.2 | |
| noise s0 | healthy to step 540 (25% train success), then gibberish | 9.3 / 10.5 / 10.2 | | 9.5 / 9.3 / 9.8 | |
| noise s1 | lost the stop token at step 200, never got it back | 14.0 / 14.0 / 16.8 | −0.03 | 3.0 / 4.0 / 4.1 | +0.03 |

**H2 has its first signal.** θ_C seed 0 solves 44% of `distinct` boards with the true line, 16% with no
line, and 4% with a false one. That's a model that reads the line and acts on it, including when the
line is wrong, which is exactly what `cf_score` was built to catch (+0.63, against about 0 for every
other run). It's one seed, and only on `distinct`; on `ineq` the same model ignores the line.

Where the first edit lands makes it plainer. θ_C seed 0 puts 100% of its `distinct` edits in the column
the line names, true or false. With no line, 19% land in the broken column, below the 25% chance rate;
θ_A seed 1 gets 34%. So the line seems to have taken over finding the broken column, even though no-line
success hasn't dropped (yet). The likely reason it's `distinct` and not `ineq`: on `distinct`,
`violated: {3}` always means column 3, a fixed rule. On `ineq`, c3 is a different pair of cells on every
board, so using the line means looking it up in the constraint list. θ_C follows a false line there only
weakly (39% of edits in the shown pair, against 25% in a truly violated one).

**H1 has no signal yet.** On the no-line eval, θ_A (15–22%) and the one usable θ_C (16–23%) end up in
the same place. So far training with the line didn't cost the model anything when the line is taken
away, and it didn't help either.

**The real problem is stability.** Three of six runs broke, in two ways:
- *Losing the stop token* (true s0 for a while, noise s1 for good), the same drift as 3e-5 in
  `grpo_lr2`, just slower.
- *Falling into gibberish* (true s1, noise s0): entropy jumps from about 0.2 to 3, replies become random
  tokens, nothing parses, every reward is 0, so the gradient is 0 and the run can never recover.

Both come from nothing anchoring the policy: `beta` is 0, so there's no pull back toward the warm start.
A KL penalty to the warm start (`beta` 0.04 is the usual default) is the standard fix and the first
thing to try. With half the runs unusable we can't compare arms at all, so this comes before more seeds.

## 2026-11-14 · GRPO learns at 1e-5 and collapses at 3e-5

`grpo_lr2` (array 382302): two runs on the `none` arm from the fixed warm start, seed 0, constant lr with
10 warmup steps, 300 steps, otherwise as `grpo_easy_sets`. W&B: [1e-5](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/v0jure8s),
[3e-5](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/06zxcuwu).

**1e-5 learns, slowly.** Rollout success goes from about 10% in the first 30 steps to about 15% in the
last 30. The held-out eval moves the same way. Success in %, mean of the last five evals (steps 200–300)
against step 0:

| | `distinct` none / true | `ineq` none / true |
|---|---|---|
| step 0 | 8.6 / 7.8 | 3.5 / 4.3 |
| steps 200–300 | 16.4 / 14.6 | 6.1 / 5.1 |

Each (set, mode) eval is 256 episodes (128 per m), so one eval has a standard error of about 2 points; the averages are
steadier than that. The run stays healthy: `stopped` is 1.0 throughout, `parse` is at least 98.5%, and
reply length stays at about 16 tokens over two turns. Entropy halves (0.66 to 0.32) and `mixed` falls
from about 50% to 42%, so the policy is sharpening, but by step 300 it still has plenty of signal left
and the curve hasn't flattened convincingly. `cf_score` stays within ±0.06 of zero.

**3e-5 collapses.** The early climb I saw in W&B didn't last. The model stops ending its replies within
50 steps (`stopped` 1.0 to 0.45 in steps 25–49, then 0), so every reply runs to the 32-token cap again.
By step 125 most replies are an `EDIT` followed by a run of `9`s. Entropy falls to about 0.006 by step
210, `mixed` to 0, and the gradient to 0: every rollout in a group is the same, so there's nothing left
to learn from. Eval success settles at exactly 20.3% on `distinct` in all three modes, which is one
fixed edit sequence that happens to solve that share of boards, not a skill.

What I take from it:
- 1e-5 is the step size to use. It's ten times the `grpo_easy_sets` lr, which didn't learn, and three
  times below where it falls apart.
- With `beta` at 0 nothing holds the stop token in place, so at larger steps the model can lose it
  again. The tail after the `EDIT` carries the same advantage as the edit, so it drifts freely. `stopped`
  is the first thing to watch on any new run.
- On the `none` arm, eval `none` ends up a point or two above `true`. That's the direction H1 predicts,
  but it's one seed of one arm and within noise; it needs the C and D arms to mean anything.
- Gains are small in absolute terms (`distinct` 16%, `ineq` 6%). Longer runs or more seeds may be worth
  more than further lr tuning.

## 2026-11-14 · Warm start with the `<|im_end|>` fix

Same 0.25 SFT as 11-10, but with `<|im_end|>` started as a copy of `<|endoftext|>` (2010aea), then the
usual eval. [SFT](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/ujchhj42), checkpoint in
`models/sft-qwen3-0.6b` (replacing the broken one). Final train loss 0.70, against 1.47 before.

The replies are clean now: 99.9% of 61,440 eval replies are exactly `EDIT r c v`, against 0.1% before.
About 60% end on `<|im_end|>` and 40% on `<|endoftext|>`. The two started out identical and SFT didn't
fully separate them. vLLM stops on both, so `stopped` now counts both (58c0578); the gate I'd set
(`stopped` > 0.95 on `<|im_end|>` alone) was the wrong test.

Success in %, none / true / residual, averaged over the (m, H) cells, and the best cell's mixed groups:

| | `spec` | `rows` | `ineq` | `distinct` |
|---|---|---|---|---|
| success | 0.3 / 0.1 / 0.4 | 0.5 / 0.6 / 0.4 | 5.4 / 4.2 / 4.5 | 9.8 / 9.2 / 9.8 |
| mixed, best cell | 12% | 11% | 45% | 59% |

- Success is about where the broken warm start was, so the junk wasn't what held success down at the
  start. It mattered for GRPO, where it diluted the update and sometimes overrode the edit.
- `distinct` has fewer mixed groups (59% vs 75%), but that's still plenty of signal for GRPO.
- The line still doesn't help (true vs none within a point everywhere), so no reliance going in.

## 2026-11-14 · The SFT warm start never learned to stop

While reading the `grpo_lr` sweep (array 382173, cancelled about halfway), the 3e-5 run's entropy fell
from about 3.5 to 0.09 at step 50. The rollouts showed why. Every reply is `EDIT r c v` followed by junk
until the 32-token cap, and at 3e-5 the junk collapsed into one repeated token. The edits themselves
stayed varied (7.8 distinct action sequences per group of 8).

The SFT checkpoint already did this: only 0.1% of its eval replies were a clean `EDIT r c v`. The
cause is the stop token. In Qwen3-0.6B-Base, `<|im_end|>` has an embedding norm of 0.35 against a
median of 0.97, so it was barely trained, and after our SFT it was 0.349. One epoch at 1e-5 moves a
weight by about 1e-3, which can't grow it. The demos did put `<|im_end|>` in the loss; the model just
couldn't learn to predict it.

What this broke:
- `parse` hid it. It only asks for an `EDIT` somewhere in the reply, so it read 98–100% throughout.
- The env takes the last `EDIT` in a reply, so junk that happens to contain another one replaces the
  model's edit with a random one.
- GRPO's update was spread over about 25 junk tokens per turn for every 5 that mattered, which may be
  why `grpo_easy_sets` didn't learn.
- `completions/clipped_ratio` (about 0.75) was real truncation. The earlier note calling it cosmetic
  was wrong.

So every result built on the warm start is invalid: the 11-10 SFT and its eval, the oracle-share
sweep, `grpo_easy_sets` and `grpo_lr`. Their run dirs are in `runs/_archive/untrained-im-end/` (and
`results/runs/_archive/…`), the checkpoints in `models/_archive/untrained-im-end/`, and the W&B runs
carry the tag `invalid-untrained-im-end`. The cold baselines and scripted policies are unaffected:
the instruct models' `<|im_end|>` is trained, and the base models were reported as not following the
format anyway.

The fix (2010aea): before SFT, if `<|im_end|>` is undertrained, copy the `<|endoftext|>` row into it,
since that's the token the base model already uses to stop. Starting it at the mean embedding doesn't
work, because the mean has an even smaller norm (0.29). Eval and rollouts now also log `stopped`, the
share of replies that end on the stop token, so this can't hide behind `parse` again.

## 2026-11-13 · `grpo_easy_sets`: first GRPO comparison across feedback modes

**Invalid**, see 2026-11-14: the warm start never learned to stop, so these numbers are off.

GRPO from the 0.25 warm start (`sft-qwen3-0.6b`) on `distinct` + `ineq` (m ∈ {1, 2}, slack 0 or 1),
one run per feedback mode and seed, 300 steps of 128 episodes, lr 1e-6 decaying linearly to 0, `beta` 0.
Eval every 25 steps on 32 held-out instances × 4 samples per cell. W&B group `grpo_easy_sets`,
run dirs `grpo_sft-qwen3-0.6b_<mode>_s<seed>_*`. (Six tasks of the first array died at step 0 on a
MASTER_PORT collision, fixed in 1010f09, and were rerun; their dirs say `failed`.)

GRPO didn't learn in any arm. Training success is about 7% at the start and end of every run, and
about 40% of groups stay mixed throughout, so there was signal to learn from. It just didn't move the
policy. Final eval, success in % averaged over the two (m, H) cells, seed 0 / seed 1:

| Mode | `distinct` none | `distinct` true | `ineq` none | `ineq` true | cf_score, `distinct` |
|---|---|---|---|---|---|
| step 0 | 10.2 | 9.8 | 1.6 | 5.9 | +0.08 |
| none | 12.9 / 9.4 | 9.8 / 11.3 | 5.1 / 2.0 | 5.1 / 2.3 | +0.02 / -0.05 |
| true | 12.1 / 9.4 | 9.8 / 10.9 | 4.7 / 3.1 | 3.1 / 3.1 | -0.00 / -0.02 |
| noise | 10.9 / 10.9 | 9.0 / 9.4 | 5.1 / 2.0 | 3.9 / 1.6 | +0.01 / -0.06 |

- With nothing learned, H1 and H2 can't be answered from this sweep. The arms differ by less than the
  seeds do, and cf_score sits around 0 everywhere.
- `residual` is left out because it's identical to `true` here, bit for bit, for the same seed.
  The residual line only adds the shortfall for sum constraints, and `distinct` and `ineq` have none.
  So the sweep was really three arms. Residual only means something on `spec` and `rows`.
- The likely reason it didn't learn is the step size. 1e-6, decaying to 0 over 300 steps, is small for
  a 0.6B model, and the policy barely moved (rollout success and eval never leave the step-0 band).
  Next would be a short lr sweep on one arm (say `none`, 3e-6 to 1e-5, constant lr) before rerunning the
  comparison. Not launched, because of the hold.
- `harness compare --group-by env.mode` counts the 0-step failed runs in `n` (they have a
  `summary.json`), so it reports n=3–4 for two real seeds. The means are still right, since failed
  runs contribute no values.

## 2026-11-13 · Oracle share in the SFT warm start

**Invalid**, see 2026-11-14: the warm start never learned to stop, so these numbers are off.

Same recipe as the 11-10 warm start, but with 0.5 and 1.0 of the demo games played by the oracle
instead of 0.25. The question was whether stronger demos give `spec` a GRPO signal without teaching
reliance on the feedback line. Same eval as before. W&B tag `oracle-sweep`, SFT
[0.5](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/62qua5ra) /
[1.0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/7cj7v58l), eval
[0.5](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/0uytujh1) /
[1.0](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/eg1rh6l5), checkpoints in
`fbrl/models/sft-qwen3-0.6b-oracle{0.5,1.0}`. Success in %, none / true / residual, averaged over the
four (m, H) cells, and the best cell's share of mixed groups.

| Oracle share | `spec` | `rows` | `ineq` | `distinct` |
|---|---|---|---|---|
| 0.25 | 0.2 / 0.1 / 0.3, 9% | 0.5 / 0.6 / 0.2, 12% | 5.2 / 4.0 / 5.5, 45% | 9.1 / 10.7 / 11.5, 75% |
| 0.5 | 0.1 / 0.2 / 0.6, 12% | 0.6 / 0.7 / 0.5, 12% | 4.7 / 4.6 / 4.5, 39% | 8.3 / 8.3 / 9.2, 62% |
| 1.0 | 0.3 / 1.6 / 1.8, 34% | 0.8 / 4.2 / 3.6, 48% | 4.9 / 4.2 / 3.8, 44% | 7.2 / 5.8 / 6.3, 47% |

- 0.5 changes nothing. It's within noise of 0.25 everywhere.
- 1.0 does open up `spec` and `rows`, but only with the line. On `spec` at m=1, H=1, success goes
  1.2% without the line to 4.9% with it (34% mixed groups vs 9%); `rows` at m=1, H=1 goes 2.0 to 8.0.
  Without the line, it's no better than 0.25. So the signal it buys is exactly the reliance we were
  worried about: all-oracle demos teach "read V(s), edit there."
- 1.0 also breaks parsing, but only when there's a line: 80–84% on `ineq` with true or residual,
  83–96% on `spec`, and 98–100% with none. Probably a line shape the demos never showed it; not checked yet.
- `distinct` gets worse as the oracle share goes up (9.1 → 7.2 with none, 75% → 47% mixed). Less
  random-edit coverage seems to cost exploration on the easy set.
- Train loss barely moves (1.63 / 1.62 / 1.57), so loss isn't a useful signal for picking the mix.

For H2 this makes 1.0 a bad warm start for the A-vs-C comparison, since the "true" arm starts out
reliant. Keep 0.25 (which `grpo_easy_sets` already uses), and if `spec` needs a signal, get it from a
curriculum rather than from the demos.

## 2026-11-10 · SFT warm start for Qwen3-0.6B-Base

**Invalid**, see 2026-11-14: the warm start never learned to stop, so these numbers are off.

One epoch on 4000 scripted games (25% played by the oracle, the rest random valid edits, modes split
evenly over none / true / noise / residual), loss on reply tokens only. Then the same eval as the
baselines. [SFT](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/toicvfm8),
[eval](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/zt3q86vr), checkpoint in
`fbrl/models/sft-qwen3-0.6b`. (The first attempt died on `warmup_ratio`, which transformers 5 dropped.)

| | `spec` | `rows` | `ineq` | `distinct` |
|---|---|---|---|---|
| success %, none / true / residual | 0.3 / 0.1 / 0.3 | 0.5 / 0.6 / 0.2 | 5.2 / 4.0 / 5.5 | 9.1 / 10.7 / 11.5 |
| mixed groups, best cell | 9% | 12% | 45% | 75% |

- The format is fixed: parse went from 0% to 98–100%.
- It lands about where the 0.6B instruct model is, so the warm start did its job and nothing more.
  `spec` still has almost no GRPO signal, while `distinct` and `ineq` have plenty.
- No sign that SFT taught reliance on the line: true vs none is +1.6 points on `distinct`, -1.2 on
  `ineq`, which is noise at this sample size. That was the worry with oracle demos, and it didn't show up.
- On-target edits on `spec` dropped (0.31 vs 0.44 for instruct at m=1, H=1). The 75% random demos
  taught it to edit anywhere, which is fine as a starting point but worth knowing.

## 2026-11-09 · GRPO smoke on `spec`

Qwen3-0.6B (instruct), 10 steps of 128 episodes, `spec` with m ∈ {1, 2}, E_C, eval every 5 steps.
About 25 s per step on an A6000. [W&B](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/mu6ujhjk),
`grpo_smoke_20261110_034424_372909`.

The pipeline works end to end: rollouts, env-masked loss, periodic eval, checkpoint. But 94–100% of
groups had identical rewards every step (`frac_reward_zero_std`), so there was nothing to learn from.
That's the cold baseline below, showing up in training.

## 2026-11-09 · Cold baselines across model sizes

64 held-out instances × 8 samples, temperature 1.0, H = m + {0, 2}, m ∈ {1, 2}. Success in %, averaged
over the four (m, H) cells, as `none → true`. W&B groups `baseline_1109` and `baseline_sizes`, runs `eval_<model>_…`.

| Model | `spec` | `rows` | `ineq` | `distinct` |
|---|---|---|---|---|
| Qwen3-0.6B | 0.1 → 0.2 | 0.7 → 1.1 | 4.5 → 4.6 | 7.0 → 8.9 |
| Qwen3-1.7B | 0.1 → 0.4 | 0.9 → 2.4 | 3.0 → 7.0 | 3.4 → 6.9 |
| Qwen3-4B | 0.3 → 0.3 | 0.7 → 3.2 | 10.4 → 12.7 | 21.0 → 23.2 |
| Qwen3-8B | 0.1 → 0.5 | 0.6 → 5.5 | 6.4 → 7.5 | 23.6 → 27.5 |

- `spec` (the proposal's set) is below 1% at every size, which is worse than a random policy (1.5% at
  m = 1). GRPO can't start on it cold. It needs the SFT warm start or a curriculum.
- `distinct` and `ineq` have enough signal for GRPO now: up to 66% of instances have mixed outcomes at 8B
  and about 50% at 0.6B.
- The feedback line starts to matter with size. On `rows`, E_C goes from about +0.4 points at 0.6B to
  +5 at 8B. So the bigger models already read the line before any training, which is worth keeping in
  mind for H2 (it's not a clean zero-reliance start for them).
- `residual` is within noise of `true` everywhere. The models don't use the extra arithmetic yet.
- 1.7B is worse than 0.6B on `distinct`, so size isn't monotonic here. Don't read much into one sample
  of 512 episodes per cell.

Base models (0.6B to 8B) parse 0–8% of replies and solve nothing. That's not a pipeline bug, just
base models without the format: 0.6B samples junk at temperature 1.0, and 8B-Base writes coherent text
but continues the conversation ("assistant… user… Constraints: …") or answers some other task. This is
the job of the SFT warm start, which is next.

## 2026-11-09 · Scripted policies on the 4x4 instances

How hard is the task, and what does knowing V(s) buy a policy that can't do arithmetic? 200 instances
per row, H = m.

| Set | m | Solving edits (of 160), m = 1 | Random | Knows V(s), random value | Greedy on \|V\| |
|---|---|---|---|---|---|
| `spec` | 1 | 1.4 | 1.5% | 4.5% | 100% |
| `spec` | 2 | | 0% | 2.0% | 95% |
| `rows` | 1 | 2.6 | 1.5% | 9.0% | 100% |
| `distinct` | 1 | 14.0 | 8.5% | 46.5% | 100% |
| `ineq` | 1 | 5.8 | 2.5% | 28.0% | 100% |

On `spec`, knowing which constraint is broken only triples a random policy's success. Most of the
difficulty is choosing the value, so E_C hands over less of the computation than it seems to. That's
the reason for adding `residual`.

## 2026-10-29 · Toy GRPO smoke (tool-calling)

The first plumbing check, on a placeholder env through TRL's tool-calling interface. 20 steps,
[W&B](https://forge.coreweave.com/wandb/cse-5100-fall-2026/fbrl/runs/rbc3oto1).
It's superseded by the plain-text `rollout_func` path, since the env feeds observations back
automatically rather than through tool calls.
