#!/bin/bash
#SBATCH --job-name=bath-lion-smoke
#SBATCH --account=jason_optai-paid
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=slurm_smoke_%j.log
#SBATCH --error=slurm_smoke_%j.log
set -euo pipefail

# Submit from the repository root. Set -M, -A, -p and --qos on sbatch.
REPO_DIR=${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$REPO_DIR"
ENV_PREFIX=${ENV_PREFIX:-/home/kangan/.conda/envs/torchtitan-macro}
export PATH="$ENV_PREFIX/bin:$PATH" PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TITANPRECOND_HF_ASSETS=${TITANPRECOND_HF_ASSETS:-$REPO_DIR/assets/hf}

case "${1:-}" in
    --dry-run|--check-config) tag=preflight ;;
    "") tag=${SLURM_JOB_ID:?Submit with sbatch or use --dry-run or --check-config} ;;
    *) echo "Expected --dry-run, --check-config or no argument" >&2; exit 2 ;;
esac
work="/scratch/$USER/titanprecond_smoke/$tag"
export HF_HOME="$work/hf" HF_DATASETS_CACHE="$work/hf/datasets" HF_HUB_CACHE="$work/hf/hub"
export XDG_CACHE_HOME="$work/cache" TRITON_CACHE_DIR="$work/triton"
export TORCHINDUCTOR_CACHE_DIR="$work/inductor" CUDA_CACHE_PATH="$work/cuda"
mkdir -p "$work"

for tool in python torchrun; do
    path=$(command -v "$tool")
    echo "$tool=$path"
    [[ $path == "$ENV_PREFIX/bin/$tool" ]] || exit 1
done
# A wheel may omit TorchTitan test files. In that case, set C4_TEST_DIR.
C4_TEST_DIR=${C4_TEST_DIR:-$(python - <<'PY'
from importlib.util import find_spec
from pathlib import Path
print(Path(find_spec("torchtitan").origin).resolve().parents[1] / "tests/assets/c4_test")
PY
)}
for file in "$C4_TEST_DIR/data.json" "$TITANPRECOND_HF_ASSETS/Qwen3-0.6B/"{tokenizer,tokenizer_config}.json; do
    [[ -s $file ]] || { echo "Missing $file. See vt_arc_kickoff/instruction.md" >&2; exit 1; }
done

config=llama3_192m_soapbath
args=(
    --optimizer.inner_optimizer_method lion --optimizer.rotation_frequency 2
    --training.steps 6 --lr_scheduler.warmup_steps 2
    --training.local_batch_size 1 --training.seq_len 1024
    --dataloader.dataset c4_test --dataloader.dataset_path "$C4_TEST_DIR"
    --dataloader.num_workers 1 --metrics.log_freq 1 --metrics.disable_color_printing
    --dump_folder "$work/output"
)
plain=(python scripts/train.py "$config" --nproc 1)
printf 'Equivalent training command without checks:\n'
printf '%q ' "${plain[@]}" "${args[@]}"
printf '\n'
worker=(vt_arc_kickoff/verify_bath_lion_smoke.py
        --module titanprecond.torchtitan_integration.config_registry --config "$config" "${args[@]}")
case "${1:-}" in
    --dry-run) exec "${plain[@]}" --dry-run "${args[@]}" ;;
    --check-config) exec python "${worker[0]}" --check-config "${worker[@]:1}" ;;
esac

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python - <<'PY'
import sys
from pathlib import Path
import torch
import titanprecond

print("Python", sys.version, "PyTorch", torch.__version__, "CUDA", torch.version.cuda)
print("titanprecond", titanprecond.__file__)
if Path(titanprecond.__file__).resolve() != Path("titanprecond/__init__.py").resolve():
    raise RuntimeError("Python imports titanprecond from another checkout")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("The smoke job requires exactly one visible GPU")
print("GPU", torch.cuda.get_device_name(0), "architectures", torch.cuda.get_arch_list())
PY
exec torchrun --standalone --nproc_per_node=1 "${worker[@]}"
