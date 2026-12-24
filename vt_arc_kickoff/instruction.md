# Run BATH-lion on Virginia Tech Advanced Research Computing (VT ARC)

Use the [smoke script](smoke_bath_lion.slurm) to check six training steps
on one graphics processing unit (GPU) with local data.
The [verifier](verify_bath_lion_smoke.py) checks the optimizer classes,
each loss and the change in the rotation bases.
After the smoke job passes, use the [training template](train_template.slurm)
to train on four GPUs with checkpoints.

## Choose the optimizer recipe

[TitanPrecond](../README.md) supplies matrix optimizers for TorchTitan.
Both Llama 3 192M and Qwen3 240M support `muon`, `muonh`, `macro` and `sso`.
Llama 3 also supports the rotation recipes `soap`, `soapbath` and `aro`.
[BATH](https://infinity-stars.github.io/blogs/BATH) uses gradient statistics
and momentum to select the bases for hidden weight matrices.
The [recipe files](../titanprecond/torchtitan_integration/configs/) set the defaults.

For BATH-lion, select `llama3_192m_soapbath` and pass
`--optimizer.inner_optimizer_method lion`.
This changes the update inside each rotated matrix.
The vector optimizer still uses `SignSGDWithMomentum` for parameters
such as normalization weights and the shared token embedding.
Run `python scripts/train.py --list` to see the other recipe names.

## Match the cluster, partition and billing account

Both scripts charge `jason_optai-paid` by default.
Check your allocation and Quality of Service (QoS) before submission.
Use only a combination that your account lists.
The following checks show account access and current partition states.
The [ARC scheduling guide](https://www.docs.arc.vt.edu/usage/job_scheduling.html)
explains how to inspect jobs and billing.

```bash
quota
sacctmgr -nP show assoc where user="$USER" account=jason_optai-paid \
  format=Cluster,Account,User,Partition,QOS%500
sinfo -M tinkercliffs,falcon,owl \
  -p a100_normal_q,h200_normal_q,l40s_normal_q,a30_normal_q,b200_normal_q
```

The following combinations use normal base QoS for this account.
Each line gives the cluster, partition and QoS in command order.
Use the [ARC cluster pages](https://www.docs.arc.vt.edu/resources/compute.html)
to check partition limits.
The [ARC GPU guide](https://www.docs.arc.vt.edu/resources/gpu.html)
lists memory capacities and hardware by cluster.

```text
-M tinkercliffs -p a100_normal_q --qos=tc_a100_normal_base
-M tinkercliffs -p h200_normal_q --qos=tc_h200_normal_base
-M falcon       -p l40s_normal_q --qos=fal_l40s_normal_base
-M falcon       -p a30_normal_q  --qos=fal_a30_normal_base
-M owl          -p b200_normal_q --qos=owl_b200_normal_base
```

Choose Ampere or newer GPUs for the shared PyTorch build.
The build uses NVIDIA Compute Unified Device Architecture (CUDA) 13.0.
Its architecture list starts at `sm_75` and omits the V100 target `sm_70`.
Skip `v100_normal_q` with this `cu130` build.
The [ARC CUDA compatibility note](https://www.docs.arc.vt.edu/resources/systemchanges/2026_01.html)
explains the V100 restriction.

## Put files where the job can read them

Keep the checkout and small job logs under `/home`.
Use the shared project directory under `/projects` for data and checkpoints you retain.
Each cluster has a separate `/scratch/$USER` with automatic file removal.
A Falcon job cannot read the TinkerCliffs scratch directory.
Slurm removes the node workspace `$TMPDIR` when the job ends.
See [ARC storage](https://www.docs.arc.vt.edu/resources/storage.html) for retention rules.

1. Open a login shell on the target cluster.
2. Clone the repository once if you need a checkout. Copy the supplied `vt_arc_kickoff/` folder into a fresh clone.
3. Run all examples from the repository root. Slurm uses this directory as `SLURM_SUBMIT_DIR`.

```bash
# Skip the clone for an existing checkout.
git clone https://github.com/ErstinAn/titanprecond.git "$HOME/titanprecond"
cd "$HOME/titanprecond"
export REPO_DIR="$PWD"
test -f vt_arc_kickoff/smoke_bath_lion.slurm
```

## Select one Python environment

### Reuse the existing environment with read access

Use this option if your account can read the environment and its TorchTitan source.
The environment supplies Python 3.12.14 and PyTorch `2.15.0.dev20260830+cu130`.
Both scripts use this prefix unless you export another `ENV_PREFIX`.
Keep the shared packages unchanged.
The checkout takes priority on `PYTHONPATH`.

```bash
export ENV_PREFIX=/home/kangan/.conda/envs/torchtitan-macro
export PATH="$ENV_PREFIX/bin:$PATH"
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
```

### Create a private environment on the target node type

For a fresh installation, use an interactive allocation on the target partition.
This example uses a TinkerCliffs A100 and the smoke example uses a Falcon A30.
Follow the [ARC Conda instructions](https://www.docs.arc.vt.edu/usage/virtual_environments/virtual_env_conda.html)
to build a private environment on each target node type.
When you change node types, switch `ENV_PREFIX` to the matching environment.
Update `PATH` in the submission shell before you repeat the checks below.
The `titan` extra pins TorchTitan to commit
`737594746fda65a6d94dc9482ef07863a80c8588`.

```bash
interact -A jason_optai-paid -p a100_normal_q --qos=tc_a100_normal_base \
  -N 1 -n 1 -c 4 --mem=32G --gres=gpu:1 -t 01:00:00
# In the interactive shell
cd "$HOME/titanprecond"
module load Miniforge3
export ENV_PREFIX="$HOME/envs/titan-a100"
export PIP_CACHE_DIR="/scratch/$USER/pip"
conda create -y -p "$ENV_PREFIX" python=3.12 pip
source activate "$ENV_PREFIX"
python -m pip install -e ".[titan]"
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.optim.Muon, torch.cuda.get_device_name())'
exit
# Back in the login shell
export ENV_PREFIX="$HOME/envs/titan-a100"
export PATH="$ENV_PREFIX/bin:$PATH"
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
```

### Check the Python paths and tokenizer

Check both executable paths before you submit.
Each path must start with `$ENV_PREFIX/bin/`.
The package path must point to `$REPO_DIR/titanprecond/__init__.py`.
Both model families need the Qwen3-0.6B tokenizer.
Download it once or set `TITANPRECOND_HF_ASSETS` to the parent of an existing `Qwen3-0.6B` directory.

```bash
command -v python
command -v torchrun
python -c 'import titanprecond, torch; print(titanprecond.__file__, torch.optim.Muon)'
bash scripts/download_assets.sh
export TITANPRECOND_HF_ASSETS="$REPO_DIR/assets/hf"
test -s "$TITANPRECOND_HF_ASSETS/Qwen3-0.6B/tokenizer.json"
```

## Check the local dataset without training

The smoke job uses `c4_test` from the Colossal Clean Crawled Corpus (C4).
The script locates `tests/assets/c4_test` in a TorchTitan source checkout.
It passes the directory through `--dataloader.dataset_path`.
If the installation omits the test data, use the following commands once.
They copy the same sample to a path that all three clusters can read.

```bash
export C4_TEST_DIR="$REPO_DIR/assets/c4_test"
mkdir -p "$C4_TEST_DIR"
rev=737594746fda65a6d94dc9482ef07863a80c8588
curl -fLsS "https://raw.githubusercontent.com/pytorch/torchtitan/$rev/tests/assets/c4_test/data.json" \
  -o "$C4_TEST_DIR/data.json"
```

Run these two checks on the login node with a writable `/scratch/$USER`.
The dry run prints the equivalent `scripts/train.py` command.
The configuration check reads six local sequences of 1,024 tokens each.
Look for `CONFIG_OK` before you request a GPU.
Neither command starts distributed training.

```bash
bash vt_arc_kickoff/smoke_bath_lion.slurm --dry-run
bash vt_arc_kickoff/smoke_bath_lion.slurm --check-config
```

## Submit one six-step smoke job

The script requests one GPU, four processor cores and 32 gigabytes of host memory for 15 minutes.
Both scripts default to `a100_normal_q` on TinkerCliffs.
The example overrides the resource settings for Falcon.
Pass `-M`, `-A`, `-p` and `--qos` to `sbatch` before the script name.
These flags select the cluster, billing account, partition and QoS, respectively.
Slurm reads `#SBATCH` directives before Bash expands variables.
See [ARC job options](https://www.docs.arc.vt.edu/usage/job_scheduling/02_slurm_options.html)
and the [sbatch manual](https://slurm.schedmd.com/sbatch.html).

1. Use `--test-only` to request a start estimate. This command creates no job.
2. Submit once with the selected options. Record the cluster and the numeric job identifier.
3. Keep the two values together. Job numbers can repeat across clusters.

```bash
cluster=falcon
opts=(-M "$cluster" -A jason_optai-paid -p a30_normal_q --qos=fal_a30_normal_base)
sbatch --test-only "${opts[@]}" vt_arc_kickoff/smoke_bath_lion.slurm
receipt=$(sbatch --parsable "${opts[@]}" vt_arc_kickoff/smoke_bath_lion.slurm)
job=${receipt%%;*}
echo "$cluster $job"
```

## Check the allocation and the six losses

Use `-M` with the submission cluster for all status commands.
The start time in `squeue --start` is an estimate.
The log appears when the job starts, with `%j` replaced by the job number.
Smoke outputs and caches use `/scratch/$USER/titanprecond_smoke/$job` on that cluster.
Use the [ARC job status instructions](https://www.docs.arc.vt.edu/usage/job_scheduling/01_slurm_overview.html)
to inspect an allocation.

```bash
squeue -M "$cluster" -j "$job"
squeue -M "$cluster" --start -j "$job"
log="slurm_smoke_$job.log"
tail -n 40 "$log"
grep -E 'NVIDIA|BATH_LION_|loss:' "$log"
sacct -M "$cluster" -j "$job" -n -P --format=JobID,State,ExitCode,Elapsed,NodeList
# Only to cancel the selected job
# scancel -M "$cluster" "$job"
```

Check the row whose first field is the job number without a suffix.
Require `COMPLETED` and `0:0`.
If accounting returns no row, repeat the query later.
A job can leave `squeue` after a failure.
Check the device name from `nvidia-smi` and the `BATH_LION_PASS` record in the log.

- The record names `SOAPBATHRotationProvider`, `LionInnerOptimizer` and `SignSGDWithMomentum`.
- The `losses` list contains six finite values in step order. The first two steps use learning rate warmup.
- The `max_abs_basis_delta` field measures the largest absolute entry change across both bases and all matrices.
- Every recorded change must be finite. At least one change at step 2, 4 or 6 must be positive.

### Read a passing Falcon log

The log for Falcon job `1170944` (December 23, 2026) identifies one NVIDIA A30.
Slurm reports `COMPLETED` and `0:0` after 92 seconds of execution.
The log shows six finite losses, from `12.47577` at step 1 to `12.09968` at step 6.
The largest absolute basis changes at steps 2, 4 and 6 are
`1.47213`, `0.49286` and `0.63926`, respectively, to five decimal places.
Use the checks above for your run. The numbers can vary between runs.

## Prepare C4 for longer training

The template streams English `allenai/c4` by default.
It places Hugging Face caches under `/scratch/$USER/titanprecond/hf`.
The compiler uses `$TMPDIR` when available.
Streaming requires network access throughout training.
For offline work, stage a local sample on the target cluster before submission.
See [Hugging Face on ARC](https://www.docs.arc.vt.edu/software/huggingface.html)
for cache settings.

Use an allocation with network access to prepare the optional sample below.
It stores 2,000 text records in the format that the `c4_test` loader reads.
The loader repeats the sample when it reaches the end.
Use it for an offline check only.
Export `LOCAL_C4_DIR` again in the submission shell if the allocation ends.

```bash
export HF_HOME="/scratch/$USER/titanprecond/hf"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export LOCAL_C4_DIR="/scratch/$USER/titanprecond/c4-sample"
mkdir -p "$LOCAL_C4_DIR"
python - <<'PY'
import json
import os
from pathlib import Path
from datasets import load_dataset

rows = load_dataset("allenai/c4", "en", split="train", streaming=True)
path = Path(os.environ["LOCAL_C4_DIR"]) / "data.json"
with path.open("w", encoding="utf-8") as output:
    for row in rows.take(2000):
        print(json.dumps({"text": row["text"]}), file=output)
PY
```

## Submit training on four A100 GPUs

The template starts four processes on one node for 1,000 steps.
It uses a local batch of two sequences per GPU and 2,048 tokens per sequence.
The training recipe uses the default refresh interval of 100 steps.
Set `DISTRIBUTOR_MODE=zero1` for Zero Redundancy Optimizer stage 1 (ZeRO-1).
Each rank then owns optimizer state for a subset of the matrices.
All ranks retain the vector state.

```bash
# For the default stream, remove any previous sample selection.
unset LOCAL_C4_DIR
# For offline training checks, use this line instead.
# export LOCAL_C4_DIR="/scratch/$USER/titanprecond/c4-sample"
export DISTRIBUTOR_MODE=zero1
bash vt_arc_kickoff/train_template.slurm --dry-run
sbatch -M tinkercliffs -A jason_optai-paid -p a100_normal_q \
  --qos=tc_a100_normal_base vt_arc_kickoff/train_template.slurm
```

### Split 2,000 steps across two submissions

Use the two submissions below instead of the single job above for a 2,000-step run.
`STEPS` sets the absolute stopping step (`--training.steps`) for each job.
`TOTAL_STEPS` sets the length of the learning rate schedule (`--lr_scheduler.total_steps`) for the full run.
TorchTitan continues only when the restored step is less than `STEPS`.
At step 1,000, setting only `TOTAL_STEPS=2000` leaves the default stop at 1,000.
The job then exits without another update.

For the first job, choose a new `DUMP_FOLDER` on TinkerCliffs.
The default directory is `/scratch/$USER/titanprecond/runs/<job>`.
If `bath-lion-01` already exists, choose a different name in both examples below.
The template saves a full checkpoint synchronously every 250 steps and at the last step.
It keeps the latest two checkpoints under `$DUMP_FOLDER/checkpoint`.

```bash
unset LOCAL_C4_DIR
export DISTRIBUTOR_MODE=zero1
export DUMP_FOLDER="/scratch/$USER/titanprecond/runs/bath-lion-01"
export STEPS=1000 TOTAL_STEPS=2000
bash vt_arc_kickoff/train_template.slurm --dry-run
sbatch -M tinkercliffs -A jason_optai-paid -p a100_normal_q \
  --qos=tc_a100_normal_base vt_arc_kickoff/train_template.slurm
```

After the first job finishes, check `slurm_train_%j.log` for the checkpoint at step 1,000.
Use the first job number in place of `%j`.
For the second job, reuse the original `DUMP_FOLDER` above `checkpoint`.
Keep the same worker count, optimizer settings and data source.
TorchTitan loads the latest checkpoint and resumes at step 1,001.
With `STEPS=2000`, the last update occurs at step 2,000.

```bash
unset LOCAL_C4_DIR
export DISTRIBUTOR_MODE=zero1
export DUMP_FOLDER="/scratch/$USER/titanprecond/runs/bath-lion-01"
export STEPS=2000 TOTAL_STEPS=2000
bash vt_arc_kickoff/train_template.slurm --dry-run
if [[ -f "$DUMP_FOLDER/checkpoint/step-1000/.metadata" ]]; then
  sbatch -M tinkercliffs -A jason_optai-paid -p a100_normal_q \
    --qos=tc_a100_normal_base vt_arc_kickoff/train_template.slurm
else
  echo "Check DUMP_FOLDER and the first job log. No job submitted."
fi
```

### Enable Weights & Biases (W&B) before submission

The smoke script always disables W&B.
The training template enables online logging only with `ENABLE_WANDB=1`.
Run `wandb login` privately before you submit training.
Keep credentials out of scripts, shell history and logs.
Set these options before the training command above.
Check the final step and its loss in W&B when the job finishes.

```bash
wandb login
export ENABLE_WANDB=1
export WANDB_PROJECT=titanprecond
```

## Diagnose a failed submission or run

- **Invalid account or QoS**. Check `sacctmgr` again. Match all three fields to one cluster. Avoid short and preemptable QoS with this account.
- **Missing scratch directory**. Start an interactive allocation on that cluster to initialize `/scratch/$USER`. Check [ARC scratch setup](https://www.docs.arc.vt.edu/resources/storage.html).
- **Import error or missing Muon**. Check `ENV_PREFIX`, `command -v torchrun` and the package path. Use the pinned TorchTitan version.
- **Missing tokenizer or data**. Check the parent in `TITANPRECOND_HF_ASSETS` and the file `$C4_TEST_DIR/data.json`. Repeat `--check-config`.
- **Download failure**. Use the local sample for offline checks. Restore network access before you resume a streaming run.
- **No compatible GPU kernel**. Compare the device name with the PyTorch architecture list. Select a compatible partition before you retry.
- **GPU memory exhausted**. Reduce `LOCAL_BATCH_SIZE` or `SEQ_LEN` in a new training run. Keep the smoke settings fixed.
- **Missing pass record**. Inspect the first error and the step losses. Class names alone do not show a basis change.
