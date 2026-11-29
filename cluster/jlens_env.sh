# Sourced by the J-lens jobs (Patrick's side). Everything lives on project storage;
# the W&B cache goes to /tmp because it fails on the project filesystem (docs/next.md).
export P=/engrfs/project/jiaxinh/patrick/projects/cse5100-fin
source $P/jlens-env/bin/activate
export HF_HOME=$P/hf_cache
export WANDB_CACHE_DIR=/tmp/$USER-wandb-cache
export WANDB_DATA_DIR=/tmp/$USER-wandb-data
export WANDB_DIR=$P/wandb
export WANDB_ENTITY=cse-5100-fall-2026
export WANDB_PROJECT=fbrl
export CKPT=$P/checkpoints
export LENS=$P/lenses
mkdir -p $WANDB_DIR $CKPT $LENS
