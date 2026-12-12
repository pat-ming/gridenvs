#!/usr/bin/env bash
# The real runs, in stages so each can be checked before the next is submitted.
#   cluster/launch.sh sft                 warm starts for 1.7B and 4B, each followed by an eval
#   cluster/launch.sh grpo 1.7b [NGPU]    E_A and E_C, seeds 0 and 1, NGPU GPUs per run (default 1)
#   cluster/launch.sh grpo 4b [NGPU] [--set grpo.max_steps=300 ...]
#   cluster/launch.sh eval <checkpoint> <tag>     final four-condition table on test
set -euo pipefail
cd /engrfs/project/jiaxinh/patrick/projects/cse5100-fin/lean
# Any 48 GB+ card. The A40 node has GPUs free but almost no CPUs, and Lean compiles need them.
EXCLUDE=${EXCLUDE:-r28-1801,a40-2205,a40-2206}
SEEDS=${SEEDS:-"0 1"}
MODES=${MODES:-"none true"}
case ${1:-} in
sft)
	for size in 1.7b 4b; do
		out=$PWD/models/sft-qwen3-$size
		sft=$(sbatch --parsable -J lean-sft-$size --gres=gpu:1 --exclude=$EXCLUDE --time=06:00:00 --export=ALL,NEEDS_LEAN=0 \
			cluster/gpu.sbatch leanrepair.train_sft --config configs/sft.yaml --config configs/models/qwen3-$size.yaml \
			--set model.name=Qwen/Qwen3-${size^^}-Base --set experiment.export=$out)
		ev=$(sbatch --parsable -J lean-eval-sft-$size --gres=gpu:1 --exclude=$EXCLUDE --time=02:00:00 --dependency=afterok:$sft \
			cluster/gpu.sbatch leanrepair.evaluate --config configs/eval.yaml --set model.name=$out \
			--set model.tag=sft-qwen3-$size --set eval.split=val --set eval.n_instances=96 --set eval.samples=4)
		echo "$size: sft $sft, eval $ev"
	done
	;;
grpo)
	size=$2; ngpu=${3:-1}; shift $(($# < 3 ? $# : 3))
	for seed in $SEEDS; do
		for mode in $MODES; do
			id=$(sbatch --parsable -J lean-grpo-$size-$mode-s$seed --gres=gpu:$ngpu --exclude=$EXCLUDE \
				--cpus-per-task=$((16 * ngpu)) --time=${TIME:-36:00:00} cluster/gpu.sbatch leanrepair.train_grpo \
				--config configs/grpo.yaml --config configs/models/qwen3-$size.yaml \
				--set env.mode=$mode --set experiment.seed=$seed "$@")
			echo "$size $mode s$seed ($ngpu GPU): $id"
		done
	done
	;;
eval)
	sbatch -J lean-eval-$3 --gres=gpu:1 --exclude=$EXCLUDE --time=04:00:00 cluster/gpu.sbatch leanrepair.evaluate \
		--config configs/eval.yaml --set model.name=$2 --set model.tag=$3 "${@:4}"
	;;
*) sed -n 2,7p "$0" ;;
esac
