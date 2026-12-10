#!/usr/bin/env bash
# Plumbing checks, a few minutes each, logged to W&B group lean_smoke. Not training runs:
# tiny data, 3 optimizer steps, weights thrown away.
#   1.7B and 4B: SFT -> export -> eval loads it in vLLM
#   1.7B and 4B: GRPO for 3 steps on one GPU and on two (the multi-GPU path)
# GRPO smokes start from the instruct checkpoints, which follow the reply format without
# a warm start, so the Lean compile path inside the rollout is exercised.
set -euo pipefail
cd /engrfs/project/jiaxinh/patrick/projects/cse5100-fin/lean
# Any 48 GB+ card. The A40 node has GPUs free but almost no CPUs, and Lean compiles need them.
EXCLUDE=${EXCLUDE:-r28-1801,a40-2205,a40-2206}
COMMON=(--set tracking.wandb.group=lean_smoke --set experiment.output_dir=$PWD/runs/smoke)
GRPO=(--config configs/grpo.yaml "${COMMON[@]}" --set grpo.max_steps=3 --set grpo.save_steps=2
	--set eval.every=2 --set eval.n_instances=6 --set eval.samples=2 --set tracking.wandb.log_model=false
	--set tracking.rollout_table_every=1)
sub() { sbatch --parsable --time=00:40:00 "$@"; }
for size in 1.7b 4b; do
	hub=Qwen/Qwen3-${size^^}
	preset=configs/models/qwen3-$size.yaml
	sft=$(sub -J smoke-sft-$size --gres=gpu:1 --exclude=$EXCLUDE --export=ALL,NEEDS_LEAN=0 cluster/gpu.sbatch leanrepair.train_sft \
		--config configs/sft.yaml --config $preset "${COMMON[@]}" --set model.name=$hub-Base \
		--set demos.n_episodes=96 --set tracking.wandb.log_model=false \
		--set experiment.export=$PWD/models/smoke-sft-$size)
	ev=$(sub -J smoke-eval-$size --gres=gpu:1 --exclude=$EXCLUDE --dependency=afterok:$sft cluster/gpu.sbatch leanrepair.evaluate \
		--config configs/eval.yaml "${COMMON[@]}" --set model.name=$PWD/models/smoke-sft-$size \
		--set model.tag=smoke-sft-$size --set eval.split=val --set eval.n_instances=6 --set eval.samples=2)
	g1=$(sub -J smoke-grpo-$size-1gpu --gres=gpu:1 --exclude=$EXCLUDE cluster/gpu.sbatch leanrepair.train_grpo \
		"${GRPO[@]}" --config $preset --set model.name=$hub --set env.mode=true)
	g2=$(sub -J smoke-grpo-$size-2gpu --gres=gpu:2 --exclude=$EXCLUDE --cpus-per-task=32 cluster/gpu.sbatch leanrepair.train_grpo \
		"${GRPO[@]}" --config $preset --set model.name=$hub --set env.mode=none)
	echo "$size: sft $sft, eval $ev, grpo-1gpu $g1, grpo-2gpu $g2"
done
