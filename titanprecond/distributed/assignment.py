import math
from collections.abc import Sequence

from titanprecond.distributed.types import ParameterRecord


def assign_owners(records: Sequence[ParameterRecord], world_size: int) -> tuple[int, ...]:
    """Greedy whole-parameter assignment across every optimizer group at once."""
    if world_size < 1:
        raise ValueError("world_size must be positive.")
    costs = []
    for record in records:
        if record.state_bytes is not None and (
            not isinstance(record.state_bytes, int) or record.state_bytes < 0
        ):
            raise ValueError(f"Invalid state_bytes for {record.stable_id!r}.")
        cost = record.estimated_cost
        if cost is None:
            cost = record.state_bytes or record.parameter.numel()
        cost = float(cost)
        if not math.isfinite(cost) or cost < 0:
            raise ValueError(f"Invalid estimated_cost for {record.stable_id!r}.")
        costs.append(cost)
    owners = [0] * len(records)
    loads = [0.0] * world_size
    counts = [0] * world_size
    for index in sorted(range(len(records)), key=lambda i: (-costs[i], records[i].stable_id)):
        owner = min(range(world_size), key=lambda rank: (loads[rank], counts[rank], rank))
        owners[index] = owner
        loads[owner] += costs[index]
        counts[owner] += 1
    return tuple(owners)
