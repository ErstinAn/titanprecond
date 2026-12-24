#!/bin/bash
#SBATCH --job-name=bath-lion-train
#SBATCH --account=jason_optai-paid
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_train_%j.log
#SBATCH --error=slurm_train_%j.log
set -euo pipefail

# Submit from the repository root. Override directives on the sbatch command line.
REPO_DIR=${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$REPO_DIR"
ENV_PREFIX=${ENV_PREFIX:-/home/kangan/.conda/envs/torchtitan-macro}
export PATH="$ENV_PREFIX/bin:$PATH" PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
for tool in python torchrun; do
    [[ $(command -v "$tool") == "$ENV_PREFIX/bin/$tool" ]] || {
        echo "Check ENV_PREFIX. Cannot find $tool in $ENV_PREFIX/bin" >&2
        exit 1
    }
done

# TorchTitan resumes from the latest checkpoint in an existing dump folder.
case "${1:-}" in
    --dry-run) tag=preflight ;;
    "") tag=${SLURM_JOB_ID:?Submit with sbatch or use --dry-run} ;;
    *) echo "Expected --dry-run or no argument" >&2; exit 2 ;;
esac
root="/scratch/$USER/titanprecond"
dump=${DUMP_FOLDER:-$root/runs/$tag}
temp=${TMPDIR:-$root/tmp/$tag}
export HF_HOME="$root/hf" HF_DATASETS_CACHE="$root/hf/datasets" HF_HUB_CACHE="$root/hf/hub"
export XDG_CACHE_HOME="$temp/cache" TRITON_CACHE_DIR="$temp/triton"
export TORCHINDUCTOR_CACHE_DIR="$temp/inductor" CUDA_CACHE_PATH="$temp/cuda"
export WANDB_DIR="$dump" WANDB_CACHE_DIR="$root/wandb-cache"
mkdir -p "$dump" "$HF_HOME" "$temp"

steps=${STEPS:-1000}
args=(
    --optimizer.inner_optimizer_method lion
    --optimizer.distributor_mode "${DISTRIBUTOR_MODE:-replicated}"
    --training.steps "$steps" --lr_scheduler.total_steps "${TOTAL_STEPS:-$steps}"
    --lr_scheduler.warmup_steps "${WARMUP_STEPS:-100}"
    --training.local_batch_size "${LOCAL_BATCH_SIZE:-2}" --training.seq_len "${SEQ_LEN:-2048}"
    --dataloader.num_workers 1 --metrics.log_freq 1
    --checkpoint.enable --checkpoint.interval "${SAVE_INTERVAL:-250}"
    --checkpoint.async_mode disabled --checkpoint.keep_latest_k 2 --dump_folder "$dump"
)
if [[ -n ${LOCAL_C4_DIR:-} ]]; then
    [[ -s $LOCAL_C4_DIR/data.json ]] || { echo "Missing $LOCAL_C4_DIR/data.json" >&2; exit 1; }
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    args+=(--dataloader.dataset c4_test --dataloader.dataset_path "$LOCAL_C4_DIR")
else
    args+=(--dataloader.dataset c4)
fi

# Authenticate with wandb login in advance. Never put a key in a script.
if [[ ${ENABLE_WANDB:-0} == 1 ]]; then
    export WANDB_MODE=online WANDB_PROJECT=${WANDB_PROJECT:-titanprecond}
    export WANDB_RUN_NAME=${WANDB_RUN_NAME:-bath-lion-$tag}
    args+=(--metrics.enable_wandb)
else
    export WANDB_MODE=disabled
fi

# One launcher starts one process per allocated GPU on this single node.
ngpu=${SLURM_GPUS_ON_NODE:-4}
if [[ ${1:-} == --dry-run ]]; then
    args+=(--dry-run)
else
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    python - "$ngpu" <<'PY'
import sys
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() != int(sys.argv[1]):
    raise RuntimeError("Check visible GPUs against SLURM_GPUS_ON_NODE")
PY
fi
exec python scripts/train.py llama3_192m_soapbath --nproc "$ngpu" "${args[@]}"
