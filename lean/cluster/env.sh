# Sourced by every Lean job. Everything lives under patrick/; W&B auth comes from ~/.netrc.
export P=/engrfs/project/jiaxinh/patrick/projects/cse5100-fin
export LEAN_ROOT=$P/lean
export PATH=$LEAN_ROOT/.venv-train/bin:$PATH
export PYTHONPATH=$LEAN_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
export HF_HOME=$P/hf_cache
export HARNESS_RUNS_DIR=$LEAN_ROOT/runs
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_ENTITY=cse-5100-fall-2026
export WANDB_PROJECT=fbrl
export WANDB_DIR=$LEAN_ROOT/wandb
# W&B's cache fails on project storage (gridenvs docs/next.md); keep it and other caches local.
export LOCAL_TMP=/tmp/$USER-lean-${SLURM_JOB_ID:-$$}
export WANDB_CACHE_DIR=$LOCAL_TMP/wandb-cache WANDB_DATA_DIR=$LOCAL_TMP/wandb-data
export TRITON_CACHE_DIR=$LOCAL_TMP/triton TORCHINDUCTOR_CACHE_DIR=$LOCAL_TMP/inductor
export VLLM_CACHE_ROOT=$LOCAL_TMP/vllm FLASHINFER_WORKSPACE_BASE=$LOCAL_TMP/flashinfer
export LEAN_VERIFY_TMP=$LOCAL_TMP/verify
export TOKENIZERS_PARALLELISM=false
mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$TRITON_CACHE_DIR" \
	"$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$FLASHINFER_WORKSPACE_BASE" "$LEAN_VERIFY_TMP"
chmod 700 "$LOCAL_TMP"
trap 'rm -rf "$LOCAL_TMP"' EXIT
