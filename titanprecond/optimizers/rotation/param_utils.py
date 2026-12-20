from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn


@dataclass(frozen=True)
class ParameterSplit:
    matrix_params: list[nn.Parameter]
    matrix_names: list[str]
    vector_params: list[nn.Parameter]


def classify_params(model: nn.Module) -> list[tuple[str, nn.Parameter, str]]:
    """Classify trainable parameters once, including tied embedding weights."""
    vector_ids = {
        id(p)
        for attr in ("tok_embeddings", "lm_head", "norm")
        if (module := getattr(model, attr, None)) is not None
        for p in module.parameters()
    }
    return [
        (name, p, "vector" if p.ndim < 2 or id(p) in vector_ids else "matrix")
        for name, p in model.named_parameters()
        if p.requires_grad
    ]


def split_matrix_and_vector_params(model: nn.Module) -> ParameterSplit:
    """Return the standalone split in named parameter order."""
    split = ParameterSplit([], [], [])
    for name, param, kind in classify_params(model):
        if kind == "matrix":
            split.matrix_params.append(param)
            split.matrix_names.append(name)
        else:
            split.vector_params.append(param)
    return split
