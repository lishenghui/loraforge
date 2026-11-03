# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shenghui Li
# Adapted from probe's qwen50_serving_20261026/allocate.py at
# 5fd6ae060d106066b306959f9a34b726a281ef4c; see docs/provenance.md.
"""Cost-aware spectral prefix selection without tensor dependencies."""

import math
from collections.abc import Mapping, Sequence


def allocate_parameter_budget(
    spectra: Mapping[str, Sequence[float]],
    costs: Mapping[str, int],
    budget: int,
    *,
    min_ranks: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Greedily select spectral prefixes under an A+B parameter budget.

    Each spectrum must include the absolute LoRA scale and descend in value.
    ``costs[name]`` is the positive cost per direction (usually input + output
    width). ``min_ranks`` reserves a prefix per module, defaulting to zero.
    Names and costs/floors must have identical keys. Stable adapter/module names
    break energy-per-cost ties, followed by the direction index.

    Only positive-energy, next-prefix directions that fit are admitted. This is
    a heuristic for unequal costs, not an exact integer optimizer. Unspent
    budget is allowed, including budgets exceeding the total available cost.
    No input is modified. The exact selected cost is sum(costs[n] * ranks[n]).
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if any(not isinstance(name, str) or not name for name in spectra):
        raise ValueError("module names must be nonempty strings")
    if set(costs) != set(spectra):
        raise ValueError("costs must have exactly the spectrum keys")
    if min_ranks is not None and set(min_ranks) != set(spectra):
        raise ValueError("min_ranks must have exactly the spectrum keys")
    ranks = {}
    candidates = []
    spent = 0
    for name in sorted(spectra):
        cost = costs[name]
        floor = 0 if min_ranks is None else min_ranks[name]
        if type(cost) is not int or cost <= 0:
            raise ValueError("direction costs must be positive integers")
        if type(floor) is not int or not 0 <= floor <= len(spectra[name]):
            raise ValueError("minimum ranks must be integers within module ranks")
        ranks[name] = floor
        spent += floor * cost
        previous = math.inf
        for index, raw in enumerate(spectra[name]):
            value = float(raw)
            if not math.isfinite(value) or not 0 <= value <= previous:
                raise ValueError("spectra must be finite, nonnegative and descending")
            energy = value * value
            if not math.isfinite(energy):
                raise ValueError("squared singular values must be finite")
            if index >= floor and energy > 0:
                candidates.append((-energy / cost, name, index))
            previous = value
    if spent > budget:
        raise ValueError("budget cannot satisfy minimum ranks")
    for _, name, index in sorted(candidates):
        if index == ranks[name] and costs[name] <= budget - spent:
            ranks[name] += 1
            spent += costs[name]
    return ranks
