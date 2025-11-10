# tools/inspect_model.py
"""
Inspect model parameter names and shapes.
Usage:
    python tools/inspect_model.py --model gpt2
"""

import argparse
from src.utils.utils import get_LLM_network
from omegaconf import OmegaConf


def inspect_model(model_name: str, device: str = "mps"):
    cfg = OmegaConf.load(f"config/model/{model_name}.yaml")

    cfg.vocab_size = 50257
    cfg.block_size = 1024
    cfg.device = device

    model = get_LLM_network(cfg)
    model_to_inspect = model.module if hasattr(model, "module") else model

    print(f"\nSuccessfully built model: {model_name}")
    print(f"{'Idx':>4s}  {'Parameter Name':60s} {'Shape'}")
    print("-" * 90)

    for i, (name, param) in enumerate(model_to_inspect.named_parameters()):
        print(f"{i:4d}: {name:60s} {tuple(param.shape)}")
        if i >= 19:
            print("... (truncated) ...")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt2", help="Model name under config/model/")
    parser.add_argument("--device", type=str, default="mps", help="Device to load model on (cpu, cuda, mps)")
    args = parser.parse_args()

    inspect_model(args.model, args.device)
