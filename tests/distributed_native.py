"""Compare native optimizer updates on two ranks with replicated updates.

Use torchrun with two ranks and --device cpu or --device cuda.
"""

import argparse
import os

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from titanprecond.torchtitan_integration import config_registry


class TinyModel(nn.Module):
    def __init__(self, dim=4):
        super().__init__()
        self.tok_embeddings = nn.Embedding(13, dim)
        self.qkv_linear = nn.Linear(dim, 3 * dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.norm = nn.RMSNorm(dim)
        self.lm_head = nn.Linear(dim, 13, bias=False)


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def run(device_type: str):
    torch.set_num_threads(1)
    local_rank = int(os.environ["LOCAL_RANK"])
    if device_type == "cuda":
        torch.cuda.set_device(local_rank)
    device = torch.device(device_type, local_rank) if device_type == "cuda" else torch.device("cpu")
    dist.init_process_group("nccl" if device_type == "cuda" else "gloo")
    try:
        if dist.get_world_size() != 2:
            raise ValueError("This baseline layout check requires exactly two ranks")
        mesh = init_device_mesh(device_type, (2, 1), mesh_dim_names=("dp_replicate", "dp_shard"))
        placements = [Replicate(), Shard(0)]
        # Exercise a 2304 x 768 projection on GPU.
        # CPU/Gloo keeps small dimensions for a lightweight component check.
        dim = 768 if device_type == "cuda" else 4
        for method in ("muon", "macro", "muonh", "sso"):
            torch.manual_seed(42)
            reference = TinyModel(dim).to(device)
            distributed = TinyModel(dim).to(device)
            distributed.load_state_dict(reference.state_dict())
            for name, parameter in list(distributed.named_parameters()):
                owner_name, _, leaf = name.rpartition(".")
                owner = distributed.get_submodule(owner_name)
                setattr(
                    owner,
                    leaf,
                    nn.Parameter(distribute_tensor(parameter.detach(), mesh, placements)),
                )
            config = getattr(config_registry, "qwen3_240m_" + method)().optimizer
            config.learning_rate = 0.003
            if method == "muonh":
                config.vector_method = "nsgd"
            if method == "macro":
                config.constraint_type = "spec"
            full_optimizer = config.build(model_parts=[reference])
            distributed_optimizer = config.build(model_parts=[distributed])
            for update in range(3):
                for (_, full), (_, sharded) in zip(
                    reference.named_parameters(), distributed.named_parameters(), strict=True
                ):
                    gradient = torch.randn_like(full)
                    full.grad = gradient.clone()
                    sharded.grad = distribute_tensor(gradient.clone(), mesh, placements)
                full_optimizer.step()
                distributed_optimizer.step()
                for (name, full), (_, sharded) in zip(
                    reference.named_parameters(), distributed.named_parameters(), strict=True
                ):
                    torch.testing.assert_close(
                        _local(sharded),
                        full,
                        rtol=0,
                        atol=0,
                        msg=f"{method} update {update + 1}: {name}",
                    )
                for full_opt, dist_opt in zip(full_optimizer, distributed_optimizer, strict=True):
                    for full_group, dist_group in zip(
                        full_opt.param_groups, dist_opt.param_groups, strict=True
                    ):
                        for full_param, dist_param in zip(
                            full_group["params"], dist_group["params"], strict=True
                        ):
                            full_state, dist_state = (
                                full_opt.state[full_param],
                                dist_opt.state[dist_param],
                            )
                            if full_state.keys() != dist_state.keys():
                                raise AssertionError("Optimizer state fields differ")
                            for key in full_state:
                                torch.testing.assert_close(
                                    _local(dist_state[key]),
                                    _local(full_state[key]),
                                    rtol=0,
                                    atol=0,
                                    msg=f"{method} state {key}",
                                )
            # The no-sharding rule must fail before orthogonalizing a local half.
            shard_mesh = mesh["dp_replicate"]
            truly_sharded = distribute_tensor(
                torch.ones(12, 4, device=device), shard_mesh, [Shard(0)]
            )
            try:
                bad = nn.Linear(4, 12, bias=False, device=device)
                bad.weight = nn.Parameter(truly_sharded)
                config.build(model_parts=[bad])
            except ValueError as error:
                assert "replicated" in str(error)
            else:
                raise AssertionError("Genuinely sharded parameter was accepted")
            dist.barrier()
            if dist.get_rank() == 0:
                print(
                    f"PASS {method}: 3 full-matrix updates and all FP32 optimizer states exactly match on Replicate x size-1 Shard; real sharding rejected",
                    flush=True,
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parser.parse_args().device)
