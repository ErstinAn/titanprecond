import torch
from torch import distributed as dist


def verify_data_distribution(logger, train_loader, epoch, rank, world_size):
    expected_batches = len(train_loader.dataset) // (train_loader.batch_size * world_size)
    logger.info(f"Rank {rank}: Has {len(train_loader)} batches, expected  ~{expected_batches}")

    first_3_batches = []

    for i, (x, _) in enumerate(train_loader):
        if i < 3:
            batch_ids = x[:, 0].cpu().tolist()
            first_3_batches.append(batch_ids)
        else:
            break
    print(f"Rank {rank}, Epoch {epoch}: First 3 batches: {first_3_batches}")
    dist.barrier()  # Ensure all ranks print at the same time


def verify_model_sync(model, rank, world_size):
    named_params = list(model.named_parameters())
    check_param_name, check_param = named_params[17]  # Change index as needed

    param_data = check_param.detach().clone()
    all_params = [torch.zeros_like(param_data) for _ in range(world_size)]

    dist.all_gather(all_params, param_data)

    if rank == 0:
        is_synced = all(torch.allclose(all_params[0], all_params[i]) for i in range(1, world_size))
        print(f"Parameter {check_param_name} synced across all processes: {is_synced}")

        if not is_synced:
            for i in range(1, world_size):
                diff = (all_params[0] - all_params[i]).abs().max().item()
                print(f"Max diff with rank {i}: {diff}")

    dist.barrier()  # Ensure all ranks print at the same time





