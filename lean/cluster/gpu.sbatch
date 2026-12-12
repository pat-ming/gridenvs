#!/usr/bin/env bash
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jiaxinh
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=r28-1801
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/engrfs/project/jiaxinh/patrick/projects/cse5100-fin/lean/logs/%x-%j.log
#
# Usage: sbatch [overrides] cluster/gpu.sbatch <python module> [args...]
#   one GPU:      sbatch -J name cluster/gpu.sbatch leanrepair.train_grpo --config ...
#   several GPUs: sbatch -J name --gres=gpu:a6000:2 --cpus-per-task=32 cluster/gpu.sbatch ...
# With more than one GPU the module runs under `accelerate launch`, one process per GPU,
# and gets `--set experiment.multi_gpu=true`. NEEDS_LEAN=0 skips the Lean copy (SFT).
set -euo pipefail
cd /engrfs/project/jiaxinh/patrick/projects/cse5100-fin/lean
source cluster/env.sh
echo "job $SLURM_JOB_ID on $SLURMD_NODENAME: $*"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if [[ "${NEEDS_LEAN:-1}" == 1 ]]; then
	source cluster/stage_lean.sh
	python -m leanrepair.verify --selftest
fi
if ((NGPU > 1)); then
	# Each rank loads its own vLLM engine; a distinct port base keeps two jobs on one node apart.
	export MASTER_PORT=$((20000 + SLURM_JOB_ID % 10000))
	accelerate launch --num_processes "$NGPU" --main_process_port "$MASTER_PORT" \
		--module "$@" --set experiment.multi_gpu=true
else
	python -m "$@"
fi
