#!/usr/bin/env bash
#SBATCH --partition=general-cpu
#SBATCH --account=engr-lab-jiaxinh
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/engrfs/project/jiaxinh/patrick/projects/cse5100-fin/lean/logs/%x-%A_%a.log
#
# Compile every instance of a split once (leanrepair.precheck), one shard per array task:
#   sbatch -J precheck-train --array=0-7 cluster/precheck.sbatch train 8
#   then: python -m leanrepair.precheck --merge
set -euo pipefail
cd /engrfs/project/jiaxinh/patrick/projects/cse5100-fin/lean
source cluster/env.sh
source cluster/stage_lean.sh
echo "job $SLURM_JOB_ID on $SLURMD_NODENAME, shard $SLURM_ARRAY_TASK_ID of $2 ($1)"
python -m leanrepair.verify --selftest
python -m leanrepair.precheck --split "$1" --shard "$SLURM_ARRAY_TASK_ID" --of "$2" ${3:+--limit $3}
