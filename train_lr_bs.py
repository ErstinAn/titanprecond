#!/usr/bin/env python
"""
Example runs:

GPT-2 + openweb
torchrun --nproc_per_node=2 train_lr_bs.py \
  --hf_model_name gpt2 \
  --dataset openwebtext \
  --streaming \
  --dist_type ddp \
  --block_size 1024 \
  --batch_size 2 \
  --grad_accum_steps 4 \
  --auto_bs \
  --bs_type WSD \
  --lr_type WSD \
  --max_steps 1000

llama3 + fineweb + fsdp
torchrun --nproc_per_node=2 train_lr_bs.py \
  --hf_model_name meta-llama/Meta-Llama-3-8B \
  --dataset fineweb \
  --fineweb_name HuggingFaceFW/fineweb-edu \
  --fineweb_config sample-10BT \
  --streaming \
  --dist_type fsdp
"""

import os
import math
import argparse
import time
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    FullStateDictConfig,
    StateDictType,
)

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset


# ----------------------------
# Distributed helpers
# ----------------------------

def setup_distributed(backend="nccl"):
    """Initialize torch.distributed if launched with torchrun; otherwise single-process."""
    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank

    # torchrun case
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            world_size=world_size,
            rank=rank,
        )
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank

    # Fallback: single-process, no DDP/FSDP
    rank, world_size, local_rank = 0, 1, 0
    return rank, world_size, local_rank


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    return (not dist.is_initialized()) or dist.get_rank() == 0


# ----------------------------
# Seeding
# ----------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------
# Batch-size schedule
# ----------------------------

def get_grad_accum_seq(max_iters: int,
                       base_grad_accum: int,
                       bs_type: str,
                       cooldown: float) -> np.ndarray:
    """
    Return an integer sequence grad_accum_seq[0..max_iters],
    such that avg(grad_accum_seq) ~= base_grad_accum.

    bs_type:
      - 'WSD'
      - 'cosine'
      - 'cyclic'
      - else: constant (1)
    """
    T = max_iters
    seq = np.zeros(T + 1, dtype=np.float64)

    if bs_type == 'WSD':
        # Warmup–stable–decay-style schedule (matching your script)
        for it in range(len(seq)):
            if it < int(T * cooldown):
                seq[it] = np.sqrt(1.0 / (T + cooldown * T - 2.0 * it))
            else:
                seq[it] = np.sqrt(1.0 / (T - cooldown * T))

    elif bs_type == 'cosine':
        t = np.arange(len(seq), dtype=np.float64)
        denom = np.pi * (T - t) - T * np.sin(np.pi * t / T)
        denom = np.clip(denom, 1e-12, None)
        seq = np.sqrt(np.pi / 2.0) * (1.0 + np.cos(np.pi * t / T)) / np.sqrt(denom)

    elif bs_type == 'cyclic':
        num_cycles = 5.0  # 5 full cycles
        cycle_length = T / num_cycles
        min_factor, max_factor = 1.0, 4.0
        for it in range(len(seq)):
            cycle_pos = (it % cycle_length) / cycle_length  # [0,1)
            if cycle_pos < 0.5:
                seq[it] = min_factor + 2.0 * cycle_pos * (max_factor - min_factor)
            else:
                seq[it] = min_factor + 2.0 * (1.0 - cycle_pos) * (max_factor - min_factor)

    else:
        # Fallback: constant
        seq[:] = 1.0

    # Normalize so that total sum(seq) ≈ base_grad_accum * max_iters, and enforce >=1
    seq = np.maximum(
        np.ceil(seq / np.sum(seq) * base_grad_accum * max_iters),
        1.0
    ).astype(np.int64)
    return seq


# ----------------------------
# LR schedule (matches your file)
# ----------------------------

def get_lr(it,
           max_iters,
           learning_rate,
           min_lr,
           lr_scheduler_type='WSD',
           cooldown=0.8):
    """
    Compute the learning rate for iteration it given a scheduler type.
    Supported types:
      - 'constant'
      - 'linear'
      - 'cosine'
      - 'cyclic'     # 5 full cycles (10 ramps)
      - 'WSD'
    """
    # CONSTANT: always the base LR
    if lr_scheduler_type == 'constant':
        return learning_rate

    # For schedulers that use a 2% warmup
    if lr_scheduler_type in ('linear', 'cosine', 'WSD'):
        warmup_iters = int(max_iters * 0.02)
    else:
        warmup_iters = 0

    # LINEAR DECAY WITH WARMUP
    if lr_scheduler_type == 'linear':
        if it < warmup_iters:
            return learning_rate * (it + 1) / (warmup_iters + 1)
        if it >= max_iters:
            return min_lr
        decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
        return min_lr + (1.0 - decay_ratio) * (learning_rate - min_lr)

    # COSINE DECAY WITH WARMUP
    if lr_scheduler_type == 'cosine':
        if it < warmup_iters:
            return learning_rate * (it + 1) / (warmup_iters + 1)
        if it >= max_iters:
            return min_lr
        decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (learning_rate - min_lr)

    # WSD: Warmup → constant → linear decay over last (1 - cooldown)
    if lr_scheduler_type == 'WSD':
        decay_start = int(max_iters * cooldown)
        if it < warmup_iters:
            return learning_rate * (it + 1) / (warmup_iters + 1)
        if it < decay_start:
            return learning_rate
        if it >= max_iters:
            return min_lr
        decay_ratio = (it - decay_start) / (max_iters - decay_start)
        return min_lr + (1.0 - decay_ratio) * (learning_rate - min_lr)

    # CYCLIC: 5 triangular cycles between min_lr and learning_rate
    if lr_scheduler_type == 'cyclic':
        num_cycles = 5.0
        cycle_length = max_iters / num_cycles
        cycle_pos = (it % cycle_length) / cycle_length  # [0,1)
        if cycle_pos < 0.5:
            return min_lr + 2 * cycle_pos * (learning_rate - min_lr)
        else:
            return min_lr + 2 * (1.0 - cycle_pos) * (learning_rate - min_lr)

    raise ValueError(f"Unknown lr_scheduler_type: {lr_scheduler_type}")


# ----------------------------
# Datasets
# ----------------------------

class FineWebDataLoader:
    """
    Data loader for FineWeb using HF datasets + tokenizer.
    """

    def __init__(
        self,
        fineweb_name: str,
        fineweb_config: str,
        hf_model_name: str,
        block_size: int,
        batch_size: int,
        streaming: bool = True,
        split: str = "train",
        seed: int = 42,
    ):
        self.block_size = block_size
        self.batch_size = batch_size
        self.streaming = streaming
        self.split = split

        self.tokenizer = AutoTokenizer.from_pretrained(hf_model_name, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        ds_kwargs = {}
        if fineweb_config is not None:
            ds_kwargs["name"] = fineweb_config

        self.dataset = load_dataset(
            fineweb_name,
            split=split,
            streaming=streaming,
            **ds_kwargs,
        )

        if dist.is_initialized():
            rank = dist.get_rank()
            seed = seed + rank

        if not streaming:
            self.dataset = self.dataset.shuffle(seed=seed)

        self._iterator = iter(self.dataset)

    def _next_text(self):
        try:
            sample = next(self._iterator)
        except StopIteration:
            self._iterator = iter(self.dataset)
            sample = next(self._iterator)
        return sample["text"]

    def get_batch(self, device):
        texts = [self._next_text() for _ in range(self.batch_size)]
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.block_size + 1,
        )
        input_ids = enc["input_ids"]  # (B, T+1)
        x = input_ids[:, :-1].to(device)
        y = input_ids[:, 1:].to(device)
        return x, y


class OpenWebTextHFDataLoader:
    """
    HF OpenWebText dataset via `load_dataset("openwebtext")` + tokenizer.
    """

    def __init__(
        self,
        hf_model_name: str,
        block_size: int,
        batch_size: int,
        streaming: bool = True,
        split: str = "train",
        seed: int = 42,
    ):
        self.block_size = block_size
        self.batch_size = batch_size
        self.streaming = streaming
        self.split = split

        self.tokenizer = AutoTokenizer.from_pretrained(hf_model_name, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.dataset = load_dataset(
            "openwebtext",
            split=split,
            streaming=streaming,
        )

        if dist.is_initialized():
            rank = dist.get_rank()
            seed = seed + rank

        if not streaming:
            self.dataset = self.dataset.shuffle(seed=seed)

        self._iterator = iter(self.dataset)

    def _next_text(self):
        try:
            sample = next(self._iterator)
        except StopIteration:
            self._iterator = iter(self.dataset)
            sample = next(self._iterator)
        return sample["text"]

    def get_batch(self, device):
        texts = [self._next_text() for _ in range(self.batch_size)]
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.block_size + 1,
        )
        input_ids = enc["input_ids"]
        x = input_ids[:, :-1].to(device)
        y = input_ids[:, 1:].to(device)
        return x, y


class MemmapDataLoader:
    """
    Memmap dataset (GPT-style): expects {train, val}.bin in data_dir, dtype=uint16.
    Typically for openwebtext that you pre-tokenized with GPT2 tokenizer.
    """

    def __init__(
        self,
        data_dir: str,
        block_size: int,
        batch_size: int,
        split: str = "train",
    ):
        self.data_dir = data_dir
        self.block_size = block_size
        self.batch_size = batch_size
        self.split = split

        filename = "train.bin" if split == "train" else "val.bin"
        path = os.path.join(self.data_dir, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Memmap file not found: {path}")
        self.data = np.memmap(path, dtype=np.uint16, mode="r")

    def get_batch(self, device):
        data = self.data
        block_size = self.block_size
        B = self.batch_size
        ix = torch.randint(len(data) - block_size - 1, (B,))
        x = torch.stack(
            [torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix]
        )
        y = torch.stack(
            [torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix]
        )
        x = x.to(device)
        y = y.to(device)
        return x, y


# ----------------------------
# Training loop
# ----------------------------

def train(args):
    # Setup distributed
    rank, world_size, local_rank = setup_distributed(backend="nccl")
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if is_main_process():
        print(f"Running training on world_size={world_size}, dist_type={args.dist_type}")
        print(f"Using device: {device}")

    # Seed with rank offset
    set_seed(args.seed + rank)

    # Model (load on CPU by default; we'll move/wrap below)
    if is_main_process():
        print(f"Loading HF model: {args.hf_model_name}")

    model = AutoModelForCausalLM.from_pretrained(
        args.hf_model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
        device_map=None,  # keep on CPU for FSDP friendliness
    )

    # Count params for logging / wandb
    total_params = sum(p.numel() for p in model.parameters())
    total_params_m = total_params / 1e6

    # Wrap with FSDP / DDP / nothing
    if args.dist_type == "fsdp":
        model.to(device)
        model = FSDP(model)
    else:
        model.to(device)
        if world_size > 1:
            model = DDP(model, device_ids=[local_rank])

    # Data loaders
    if args.dataset == "fineweb":
        if is_main_process():
            print(
                f"Using FineWeb dataset: {args.fineweb_name}, "
                f"config={args.fineweb_config}, split=train"
            )
        train_loader = FineWebDataLoader(
            fineweb_name=args.fineweb_name,
            fineweb_config=args.fineweb_config,
            hf_model_name=args.hf_model_name,
            block_size=args.block_size,
            batch_size=args.batch_size,
            streaming=args.streaming,
            split="train",
            seed=args.seed,
        )
        val_loader = FineWebDataLoader(
            fineweb_name=args.fineweb_name,
            fineweb_config=args.fineweb_config,
            hf_model_name=args.hf_model_name,
            block_size=args.block_size,
            batch_size=args.batch_size,
            streaming=args.streaming,
            split="train",
            seed=args.seed + 1,
        )

    elif args.dataset == "openwebtext":
        if is_main_process():
            print("Using HF openwebtext dataset")
        train_loader = OpenWebTextHFDataLoader(
            hf_model_name=args.hf_model_name,
            block_size=args.block_size,
            batch_size=args.batch_size,
            streaming=args.streaming,
            split="train",
            seed=args.seed,
        )
        val_loader = OpenWebTextHFDataLoader(
            hf_model_name=args.hf_model_name,
            block_size=args.block_size,
            batch_size=args.batch_size,
            streaming=args.streaming,
            split="train",
            seed=args.seed + 1,
        )

    elif args.dataset == "memmap":
        if is_main_process():
            print(f"Using memmap dataset at: {args.data_dir}")
        train_loader = MemmapDataLoader(
            data_dir=args.data_dir,
            block_size=args.block_size,
            batch_size=args.batch_size,
            split="train",
        )
        val_loader = MemmapDataLoader(
            data_dir=args.data_dir,
            block_size=args.block_size,
            batch_size=args.batch_size,
            split="val",
        )

    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    # Batch-size schedule
    grad_accum_seq = None
    if args.auto_bs:
        grad_accum_seq = get_grad_accum_seq(
            max_iters=args.max_steps,
            base_grad_accum=args.grad_accum_steps,
            bs_type=args.bs_type,
            cooldown=args.cooldown,
        )
        if is_main_process():
            print(f"Using batch-size schedule: bs_type={args.bs_type}, cooldown={args.cooldown}")
    else:
        if is_main_process():
            print("Using constant grad_accum_steps =", args.grad_accum_steps)

    # wandb setup (rank 0 only)
    wandb_run = None
    if args.wandb_log and is_main_process():
        try:
            import wandb
            run_name = args.wandb_run_name
            if run_name is None:
                short_model_name = args.hf_model_name.split("/")[-1]
                run_name = (
                    f"{short_model_name}-params{total_params_m:.0f}M-"
                    f"dset{args.dataset}-bs{args.batch_size}-autoBS{args.auto_bs}-"
                    f"{args.dist_type}"
                )
            config = vars(args).copy()
            config["world_size"] = world_size
            config["total_params_m"] = total_params_m
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=run_name,
                config=config,
                id=args.wandb_id if args.wandb_id is not None else None,
                resume="allow" if args.wandb_id is not None else None,
            )
        except ImportError:
            print("wandb is not installed; disabling wandb logging.")
            args.wandb_log = False
            wandb_run = None

    # Training loop
    global_step = 0
    best_val_loss = float("inf")
    start_time = time.time()

    def evaluate(step_for_log=None):
        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(args.eval_batches):
                x, y = val_loader.get_batch(device)
                outputs = model(input_ids=x, labels=y)
                loss = outputs.loss
                losses.append(loss.detach())
        loss_tensor = torch.stack(losses)
        if dist.is_initialized():
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            loss_tensor = loss_tensor / dist.get_world_size()
        mean_loss = loss_tensor.mean().item()
        model.train()
        if is_main_process():
            print(f"[step {global_step}] eval loss={mean_loss:.4f}")
            if wandb_run is not None:
                import wandb
                wandb.log({"val/loss": mean_loss}, step=step_for_log if step_for_log is not None else global_step)
        return mean_loss

    if is_main_process():
        print("Starting training...")

    while global_step < args.max_steps:
        if args.auto_bs:
            current_grad_accum = int(grad_accum_seq[min(global_step, args.max_steps)])
        else:
            current_grad_accum = args.grad_accum_steps

        optimizer.zero_grad(set_to_none=True)

        # gradient accumulation steps
        for micro_step in range(current_grad_accum):
            x, y = train_loader.get_batch(device)

            use_no_sync = hasattr(model, "no_sync") and (micro_step < current_grad_accum - 1)
            if use_no_sync:
                with model.no_sync():
                    outputs = model(input_ids=x, labels=y)
                    loss = outputs.loss / current_grad_accum
                    loss.backward()
            else:
                outputs = model(input_ids=x, labels=y)
                loss = outputs.loss / current_grad_accum
                loss.backward()

        # LR update (your scheduler)
        lr = get_lr(
            it=global_step,
            max_iters=args.max_steps,
            learning_rate=args.lr,
            min_lr=args.min_lr,
            lr_scheduler_type=args.lr_type,
            cooldown=args.cooldown,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.step()

        global_step += 1

        # Logging
        world_sz = dist.get_world_size() if dist.is_initialized() else 1
        if is_main_process() and (global_step % args.log_interval == 0 or global_step == 1):
            elapsed = time.time() - start_time
            steps_per_sec = global_step / max(1e-9, elapsed)
            tokens_per_step = current_grad_accum * world_sz * args.batch_size * args.block_size
            print(
                f"[step {global_step}/{args.max_steps}] "
                f"loss={loss.item():.4f} lr={lr:.3e} "
                f"grad_accum={current_grad_accum} "
                f"tokens/step={tokens_per_step:,} "
                f"({steps_per_sec:.2f} steps/s)"
            )
            if wandb_run is not None:
                import wandb
                wandb.log(
                    {
                        "train/loss": float(loss.item()),
                        "train/lr": float(lr),
                        "train/grad_accum": int(current_grad_accum),
                        "train/tokens_per_step": int(tokens_per_step),
                    },
                    step=global_step,
                )

        # Eval + checkpoint
        if global_step % args.eval_interval == 0 or global_step == args.max_steps:
            val_loss = evaluate(step_for_log=global_step)
            if is_main_process() and val_loss < best_val_loss:
                best_val_loss = val_loss
                os.makedirs(args.out_dir, exist_ok=True)
                ckpt_path = os.path.join(args.out_dir, "best")

                # Save in HF format. For FSDP we gather a full state dict.
                if isinstance(model, FSDP):
                    full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
                    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_cfg):
                        state_dict = model.state_dict()
                    base_model = AutoModelForCausalLM.from_pretrained(
                        args.hf_model_name,
                        torch_dtype=torch.float32,
                        device_map="cpu",
                    )
                    base_model.load_state_dict(state_dict, strict=False)
                    base_model.save_pretrained(ckpt_path)
                else:
                    model_to_save = model.module if isinstance(model, DDP) else model
                    model_to_save.save_pretrained(ckpt_path)

                print(f"  (new best val loss, saved to {ckpt_path})")
                if wandb_run is not None:
                    import wandb
                    wandb.log({"val/best_loss": best_val_loss}, step=global_step)

    if is_main_process():
        print("Training finished.")

    if wandb_run is not None:
        wandb_run.finish()

    cleanup_distributed()


# ----------------------------
# Main / argument parsing
# ----------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="DDP/FSDP training for HF causal LM (GPT2/LLaMA/etc) on FineWeb / OpenWebText / memmap with BS+LR schedule"
    )

    # Model
    parser.add_argument(
        "--hf_model_name",
        type=str,
        default="meta-llama/Meta-Llama-3-8B",
        help="HF model id, e.g. 'meta-llama/Meta-Llama-3-8B' or 'gpt2'",
    )

    # Dist type
    parser.add_argument(
        "--dist_type",
        type=str,
        default="ddp",
        choices=["ddp", "fsdp"],
        help="Distributed wrapper type",
    )

    # Dataset options
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["fineweb", "openwebtext", "memmap"],
        default="fineweb",
        help="Which dataset to use",
    )
    parser.add_argument(
        "--fineweb_name",
        type=str,
        default="HuggingFaceFW/fineweb-edu",
        help="HF dataset id for FineWeb",
    )
    parser.add_argument(
        "--fineweb_config",
        type=str,
        default="sample-10BT",
        help="FineWeb config/subset name (set 'none' to use default)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming mode for HF datasets (FineWeb / openwebtext)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/openwebtext",
        help="Data directory for memmap dataset (train.bin / val.bin)",
    )

    # Training hyperparameters
    parser.add_argument("--block_size", type=int, default=1024, help="Sequence length")
    parser.add_argument("--batch_size", type=int, default=2, help="Per-GPU batch size")

    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=4,
        help="Base gradient accumulation steps (average if auto_bs=True)",
    )
    parser.add_argument(
        "--auto_bs",
        action="store_true",
        help="Enable batch-size schedule via get_grad_accum_seq",
    )
    parser.add_argument(
        "--bs_type",
        type=str,
        default="WSD",
        choices=["WSD", "cosine", "cyclic"],
        help="Batch-size schedule type",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=0.8,
        help="Cooldown fraction for WSD (for both BS and LR WSD)",
    )

    parser.add_argument("--max_steps", type=int, default=1000, help="Total training steps")
    parser.add_argument("--lr", type=float, default=3e-5, help="Base (max) learning rate")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Min LR in schedulers")

    parser.add_argument(
        "--lr_type",
        type=str,
        default="WSD",
        choices=["constant", "linear", "cosine", "cyclic", "WSD"],
        help="Learning rate scheduler type",
    )

    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay")

    # Logging / eval / checkpoint
    parser.add_argument("--eval_interval", type=int, default=200, help="Eval every N steps")
    parser.add_argument("--eval_batches", type=int, default=10, help="Eval batches per eval")
    parser.add_argument("--log_interval", type=int, default=50, help="Log every N steps")
    parser.add_argument("--out_dir", type=str, default="./checkpoints", help="Checkpoint output dir")

    # wandb
    parser.add_argument(
        "--wandb_log",
        action="store_true",
        help="Enable wandb logging (rank 0 only)",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="hf_bs_schedule",
        help="wandb project name",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=None,
        help="Optional wandb run name (otherwise auto-generated)",
    )
    parser.add_argument(
        "--wandb_id",
        type=str,
        default=None,
        help="Optional wandb run id for resume",
    )

    # Misc
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    if isinstance(args.fineweb_config, str) and args.fineweb_config.lower() == "none":
        args.fineweb_config = None
    return args


if __name__ == "__main__":
    args = parse_args()
    train(args)
