# Setup and how to run

Everything lives under `/engrfs/project/jiaxinh/patrick/projects/cse5100-fin/lean`.

## Pieces

| Piece | Where | Notes |
|---|---|---|
| Data | `data/april/` | APRIL (`uw-math-ai/APRIL`, Apache-2.0), `data_by_split.zip` unpacked |
| Instances | `data/repair/{train,val,test}.jsonl` | `python -m leanrepair.data --train 16200`: single-line faults in a 4-10 line last declaration with at least 3 proof lines; error types capped to equal shares |
| Checked instances | `data/repair/*.checked.jsonl` | `cluster/precheck.sbatch`, then `python -m leanrepair.precheck --merge`: the broken file must fail and the reference fix must compile; stores Lean's first error |
| Lean | `tools/elan`, `verifier/` | Lean 4.22.0-rc4 (APRIL's version) and Mathlib tag `v4.22.0-rc4`, cache from `lake exe cache get` |
| Lean on local disk | `verifier/lean-bundle.tar`, `cluster/stage_lean.sh` | toolchain + every `.olean`, unpacked once per node |
| Python | `.venv-train` | `uv sync --frozen` from `../gridenvs/uv.lock` (TRL 1.16, vLLM 0.30, torch 2.13) |

Two things that cost time:
- Mathlib's cache tool ships its own `curl`, which can't find the system certificates here. Set
  `SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt` before `lake exe cache get`.
- Lean memory-maps Mathlib's 4.5 GB of `.olean` files. Off project storage one `import Mathlib`
  took over 10 minutes; off node-local disk a proof compiles in 1-5 s. Every job sources
  `cluster/stage_lean.sh` first.

## The task

One instance is a Lean file whose last declaration has one faulty line. The model sees the file
with that declaration's lines numbered and replies `EDIT k` and the new line. The env applies the
edit and compiles. The episode ends when the file compiles or after H = 2 turns; reward is 1 if it
compiles. Observation modes: `none` (E_A), `true` (E_C: Lean's first error, `error: line k:
<message>`), `noise` (filler of the same length), `counterfactual` (Lean's message with the line
moved to another proof line; eval only).

## Running

```sh
# warm start
sbatch -J sft17 --export=ALL,NEEDS_LEAN=0 cluster/gpu.sbatch leanrepair.train_sft --config configs/sft.yaml \
    --set experiment.export=$PWD/models/sft-qwen3-1.7b
# GRPO, one GPU
sbatch -J grpo17_true_s0 cluster/gpu.sbatch leanrepair.train_grpo --config configs/grpo.yaml \
    --config configs/models/qwen3-1.7b.yaml --set env.mode=true --set experiment.seed=0
# GRPO, two GPUs (multi_gpu is set by the script)
sbatch -J grpo4_true_s0 --gres=gpu:a6000:2 --cpus-per-task=32 cluster/gpu.sbatch leanrepair.train_grpo ...
# final four-condition eval
sbatch -J eval cluster/gpu.sbatch leanrepair.evaluate --config configs/eval.yaml \
    --set model.name=<checkpoint> --set model.tag=<name>
```
