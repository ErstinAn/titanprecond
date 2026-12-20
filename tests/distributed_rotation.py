"""Compare SOAP and SOAPBATH across a step-3 checkpoint and a step-4 basis change.

Use torchrun with four ranks and --device cpu or --device cuda.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torchtitan.components.lr_scheduler import LRSchedulersContainer

from titanprecond.distributed import (
    DistributorConfig,
    ParameterRecord,
    create_distributor,
)
from titanprecond.optimizers import RotationOptimizer
from titanprecond.torchtitan_integration import (
    RotationCheckpointManager,
    TitanPrecondOptimizersContainer,
)


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(8, 8 + 4 * (i % 2)) for i in range(8))
        self.tok_embeddings = nn.Embedding(16, 8)
        self.norm = nn.LayerNorm(8)
        self.lm_head = nn.Linear(8, 16, bias=False)


def local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def build(method, dtype, device, mesh=None):
    torch.manual_seed(314)
    model = TinyModel().to(device=device, dtype=dtype)
    if mesh is not None:
        for module in model.modules():
            for name, param in list(module.named_parameters(recurse=False)):
                setattr(
                    module,
                    name,
                    nn.Parameter(
                        distribute_tensor(param.detach(), mesh, [Replicate(), Shard(0)])
                    ),
                )
    config = TitanPrecondOptimizersContainer.Config(
        config_path=str(
            Path(__file__).resolve().parents[1]
            / "titanprecond/torchtitan_integration/configs"
            / f"{method}.yaml"
        ),
        distributor_mode="zero1" if mesh is not None else "replicated",
        learning_rate=0.01,
        rotation_frequency=2,
        inner_optimizer_method="adam",
        vector_method="adamw" if method == "soapbath" else "signsgd",
    )
    optimizer = config.build(model_parts=[model])
    scheduler = LRSchedulersContainer.Config(warmup_steps=1).build(
        optimizers=optimizer, training_steps=6
    )
    return model, optimizer, scheduler


def manager(run, folder):
    model, optimizer, scheduler = run
    return RotationCheckpointManager.Config(
        enable=True,
        folder=str(folder),
        interval=3,
        last_save_model_only=False,
        keep_latest_k=0,
        initial_load_model_only=False,
    ).build(
        model_parts=[model],
        optimizers=optimizer,
        lr_schedulers=scheduler,
        dataloader=None,
        sd_adapter=None,
        states={},
    )


def gradients(models: list[nn.Module], step: int, device: torch.device) -> None:
    generator = torch.Generator(device=device).manual_seed(100 + step)
    named = [dict(model.named_parameters()) for model in models]
    for index, (name, param) in enumerate(named[0].items()):
        if step == 2 and index == 1:  # Skip one vector, refresh all matrices.
            for parameters in named:
                parameters[name].grad = None
            continue
        gradient = torch.randn(param.shape, generator=generator, device=device)
        gradient.mul_(0.01 * (dist.get_rank() + 1))
        dist.all_reduce(gradient)
        gradient.div_(dist.get_world_size())
        for parameters in named:
            target = parameters[name]
            value = gradient.to(dtype=target.dtype).clone()
            target.grad = (
                DTensor.from_local(value, target.device_mesh, target.placements)
                if isinstance(target, DTensor)
                else value
            )


def compare_state(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare_state(a[key], b[key])
    elif isinstance(a, torch.Tensor):
        torch.testing.assert_close(local(a), local(b), rtol=0, atol=0, check_stride=True)
    else:
        assert a == b, (a, b)


def compare(reference, other):
    a, opt_a, sched_a = reference
    b, opt_b, sched_b = other
    torch.testing.assert_close(
        [local(p) for p in a.parameters()],
        [local(p) for p in b.parameters()],
        rtol=0,
        atol=0,
    )
    assert sched_a.state_dict() == sched_b.state_dict()
    for lhs, rhs in zip(opt_a, opt_b, strict=True):
        assert lhs.param_groups[0]["lr"] == rhs.param_groups[0]["lr"]
        if isinstance(rhs, RotationOptimizer):
            assert set(rhs.state) == {r.parameter for r in rhs.distributor.owned_parameters}
        else:
            assert set(rhs.state) == set(rhs.param_groups[0]["params"])
        for p, q in zip(
            lhs.param_groups[0]["params"], rhs.param_groups[0]["params"], strict=True
        ):
            if q in rhs.state:
                compare_state(lhs.state[p], rhs.state[q])


def advance(runs, step, device):
    gradients([model for model, _, _ in runs], step, device)
    for _, optimizer, scheduler in runs:
        optimizer.step()
        scheduler.step()
        matrix = optimizer.optimizers[0]
        assert isinstance(matrix, RotationOptimizer)
        owned = matrix.distributor.owned_parameters
        assert set(matrix.state) == {r.parameter for r in owned}
        assert all(state["step"] == step for state in matrix.state.values())
        expected = len(owned) if step % 2 == 0 else 0
        assert matrix.basis_execution_stats()["refresh_tensors"] == expected
    for other in runs[1:]:
        compare(runs[0], other)


def exercise(method, dtype, device, mesh, output):
    reference = build(method, dtype, device)
    zero = build(method, dtype, device, mesh)
    runs = [reference, zero]
    for step in (1, 2, 3):
        advance(runs, step, device)

    matrix = zero[1].optimizers[0]
    owned = matrix.distributor.owned_parameters
    names = [None] * dist.get_world_size()
    dist.all_gather_object(names, [r.stable_id for r in owned])
    assert all(names)
    assert sorted(n for rank in names for n in rank) == sorted(
        r.stable_id for r in matrix.distributor.records
    )

    # Restore both modes into fresh objects. Include the optimizer and scheduler.
    for continuous, layout in [(reference, None), (zero, mesh)]:
        path = output / method / str(dtype) / continuous[1].distributor_mode
        writer = manager(continuous, path)
        try:
            saved = writer.save(3)
            assert saved
        finally:
            writer.close()
        restored = build(method, dtype, device, layout)
        reader = manager(restored, path)
        try:
            loaded = reader.load(3)
            assert loaded
        finally:
            reader.close()
        compare(continuous, restored)
        runs.append(restored)
    advance(runs, 4, device)
    advance(runs, 5, device)

    # With one inconsistent gradient mask, all ranks must fail before the gather.
    zero[1].zero_grad()
    first = matrix.distributor.records[0].parameter
    if dist.get_rank() == 0:
        first.grad = torch.zeros_like(first)
    try:
        matrix.step()
    except ValueError as error:
        assert "presence masks differ" in str(error)
    else:
        raise AssertionError("Mismatched gradient masks were accepted")
    if dist.get_rank() == 0:
        print(
            f"PASS {method} {dtype} owners={list(map(len, names))} frequency=2 "
            "replicated and zero1 exact through step 5, save 3, refresh 4, mask rejected",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if args.device == "cuda" else "gloo", timeout=timedelta(minutes=3)
    )
    try:
        assert dist.get_world_size() == 4, "Run this regression with four ranks"
        mesh = init_device_mesh(args.device, (4, 1), mesh_dim_names=("dp_replicate", "fsdp"))
        # A malformed matrix on just one rank must stop every peer before
        # ownership assignment or the first parameter exchange.
        for shape in ((0, 3), (3, 0)):
            model = nn.Module()
            local_shape = shape if dist.get_rank() == 0 else (3, 3)
            model.weight = nn.Parameter(torch.empty(local_shape, device=device))
            config = TitanPrecondOptimizersContainer.Config(
                config_path=str(
                    Path(__file__).resolve().parents[1]
                    / "titanprecond/torchtitan_integration/configs/soapbath.yaml"
                ),
                distributor_mode="zero1",
            )
            try:
                config.build(model_parts=[model], process_group=dist.group.WORLD)
            except ValueError as error:
                assert "positive dimensions" in str(error)
            else:
                raise AssertionError(f"Missing collective shape rejection for {shape}")
        if dist.get_rank() == 0:
            print("PASS four ranks reject zero rows and zero columns on rank 0", flush=True)
        with tempfile.TemporaryDirectory() as directory:
            folders = [directory]
            dist.broadcast_object_list(folders, src=0)
            for method in ("soapbath", "soap"):
                for dtype in (torch.float32, torch.bfloat16):
                    exercise(method, dtype, device, mesh, Path(folders[0]))
            dist.barrier()

        sharded = distribute_tensor(
            torch.ones(8, 8, device=device), mesh["dp_replicate"], [Shard(0)]
        )
        try:
            create_distributor(
                [ParameterRecord("sharded", sharded, 0)],
                DistributorConfig(mode="zero1"),
                process_group=dist.group.WORLD,
            )
        except ValueError as error:
            assert "replicated" in str(error)
        else:
            raise AssertionError("Genuinely sharded parameters were accepted")
        if dist.get_rank() == 0:
            print("PASS four ranks, real sharding rejected", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
