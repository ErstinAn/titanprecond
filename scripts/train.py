#!/usr/bin/env python3
"""Train Llama 3 192M or Qwen3 240M on C4 with TitanPrecond.

Wraps torchrun so a fresh checkout is one command away from training:

    bash scripts/download_assets.sh
    python scripts/train.py llama3_192m_soap
    python scripts/train.py qwen3_240m_macro

Defaults to every visible GPU. Anything after the config name is forwarded
verbatim to torchtitan, so the optimizer YAML can be overridden inline:

    python scripts/train.py llama3_192m_soapbath --optimizer.distributor_mode zero1
    python scripts/train.py qwen3_240m_sso --optimizer.constraint_type spec
    python scripts/train.py qwen3_240m_macro --training.dtype bfloat16 --optimizer.kahan True

Run with --dry-run to print the torchrun command without executing it.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_MODULE = "titanprecond.torchtitan_integration.config_registry"

# Streaming c4 makes one HTTP request per shard and httpx logs every one at INFO,
# which buries the loss lines under thousands of signed CDN URLs. torchtitan sets
# the root logger to INFO in the worker, so this cannot be turned off from here --
# filter it out of the child's output instead. Use --raw to keep everything.
_NOISE = re.compile(r"- (httpx|httpcore|urllib3|filelock|fsspec) - (INFO|DEBUG) -")

CONFIGS = {
    "llama3_192m_muon": "stock torch.optim.Muon",
    "llama3_192m_macro": "MACRO",
    "llama3_192m_muonh": "MuonH",
    "llama3_192m_sso": "SSO (Spectral Sphere Optimizer)",
    "llama3_192m_soap": "SOAP with Adam",
    "llama3_192m_soapbath": "SOAPBATH with SignSGD",
    "llama3_192m_aro": "ARO with SignSGD",
    "qwen3_240m_muon": "stock torch.optim.Muon, no manifold constraint",
    "qwen3_240m_macro": "MACRO",
    "qwen3_240m_muonh": "MuonH",
    "qwen3_240m_sso": "SSO (Spectral Sphere Optimizer)",
}


def _visible_gpu_count() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return len([d for d in visible.split(",") if d.strip() != ""])
    try:
        import torch

        return torch.cuda.device_count()
    except Exception:
        return 0


def _check_assets(config: str) -> None:
    """The configs point hf_assets_path at a tokenizer directory that is not
    committed. Fail here with the fix rather than deep inside the dataloader."""
    root = os.environ.get("TITANPRECOND_HF_ASSETS", str(REPO_ROOT / "assets" / "hf"))
    tokenizer = Path(root) / "Qwen3-0.6B" / "tokenizer.json"
    if not tokenizer.is_file():
        sys.exit(
            f"Tokenizer assets not found at {tokenizer}\n"
            f"Run:  bash scripts/download_assets.sh\n"
            f"Or point TITANPRECOND_HF_ASSETS at a directory holding Qwen3-0.6B/."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="qwen3_240m_macro",
        help="config builder name (default: %(default)s)",
    )
    parser.add_argument(
        "--nproc",
        type=int,
        default=None,
        help="processes (GPUs) to launch; default is every visible GPU",
    )
    parser.add_argument(
        "--list", action="store_true", help="list the available configs and exit"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the command without running it"
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="do not filter per-request HTTP logging out of the output",
    )
    args, passthrough = parser.parse_known_args()

    if args.list:
        width = max(len(n) for n in CONFIGS)
        for name, desc in CONFIGS.items():
            print(f"  {name:<{width}}  {desc}")
        return

    if args.config not in CONFIGS:
        sys.exit(
            f"Unknown config {args.config!r}. Available: {', '.join(CONFIGS)}\n"
            f"(Any builder in {CONFIG_MODULE} works; this list is the curated set.)"
        )

    nproc = args.nproc if args.nproc is not None else _visible_gpu_count()
    if nproc < 1:
        sys.exit(
            "No GPUs visible. Pass --nproc N to force a process count, or set "
            "CUDA_VISIBLE_DEVICES."
        )

    if shutil.which("torchrun") is None:
        sys.exit("torchrun not found on PATH. Install torch, or activate your env.")

    _check_assets(args.config)

    cmd = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        "--rdzv_backend=c10d",
        "--rdzv_endpoint=localhost:0",
        f"--local-ranks-filter={os.environ.get('LOG_RANK', '0')}",
        "--role=rank",
        "--tee=3",
        "-m",
        "torchtitan.train",
        "--module",
        CONFIG_MODULE,
        "--config",
        args.config,
        *passthrough,
    ]

    print(f"[train.py] {args.config} on {nproc} GPU(s)")
    print(f"[train.py] {' '.join(cmd)}", flush=True)
    if args.dry_run:
        return
    if args.raw:
        raise SystemExit(subprocess.call(cmd))

    dropped = 0
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if _NOISE.search(line):
            dropped += 1
            continue
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if dropped:
        print(f"[train.py] filtered {dropped} per-request HTTP log lines (--raw keeps them)")
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
