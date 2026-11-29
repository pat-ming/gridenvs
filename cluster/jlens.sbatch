#!/usr/bin/env bash
#SBATCH --partition=general-gpu
#SBATCH --account=engr-lab-jiaxinh
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/engrfs/project/jiaxinh/patrick/projects/cse5100-fin/logs/%x-%j.log
#
# J-lens jobs (Patrick's side): sbatch [overrides] cluster/jlens.sbatch <python module> [args...]
set -euo pipefail
source /engrfs/project/jiaxinh/patrick/projects/cse5100-fin/gridenvs/cluster/jlens_env.sh
echo "job $SLURM_JOB_ID on $SLURMD_NODENAME"
nvidia-smi
cd "$P/gridenvs" && exec python -m "$@"
