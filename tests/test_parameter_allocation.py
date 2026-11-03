"""Cost and prefix regressions for the paper's greedy spectral policy."""

import copy
import itertools

import pytest

from loraforge.compression import allocate_parameter_budget


def test_heterogeneous_costs_and_unspent_budget():
    # Highest-density direction does not fit; a cheaper later candidate does.
    spectra = {"wide": [10, 9], "small": [4, 2]}
    assert allocate_parameter_budget(spectra, {"wide": 8, "small": 2}, 3) == {
        "small": 1,
        "wide": 0,
    }


def test_floors_preserve_prefixes_even_with_zero_energy():
    spectra = {"a": [9, 3, 0], "b": [8, 0, 0]}
    costs = {"a": 3, "b": 4}
    original = copy.deepcopy(spectra)
    ranks = allocate_parameter_budget(spectra, costs, 13, min_ranks={"a": 1, "b": 2})
    assert ranks == {"a": 1, "b": 2}
    assert spectra == original
    assert sum(costs[n] * ranks[n] for n in ranks) == 11
    assert allocate_parameter_budget(spectra, costs, 100) == {"a": 2, "b": 1}


def test_ties_are_stable_and_obey_prefix_order():
    for names in itertools.permutations(["a", "b", "c"]):
        spectra = {name: [2, 2] for name in names}
        assert allocate_parameter_budget(spectra, dict.fromkeys(names, 2), 6) == {
            "a": 2,
            "b": 1,
            "c": 0,
        }


def test_greedy_is_not_claimed_to_be_an_integer_optimum():
    # a has greater energy/cost, but b alone retains more total energy.
    assert allocate_parameter_budget({"a": [3], "b": [4]}, {"a": 3, "b": 6}, 6) == {
        "a": 1,
        "b": 0,
    }


def test_paper_half_uniform_floor_and_matched_cost():
    original = {"a": 64, "b": 24, "c": 8}
    costs = {"a": 7, "b": 4, "c": 2}
    uniform = {n: max(1, r // 12) for n, r in original.items()}
    floors = {n: max(1, (u + 1) // 2) for n, u in uniform.items()}
    budget = sum(costs[n] * u for n, u in uniform.items())
    ranks = allocate_parameter_budget(
        {n: list(range(r, 0, -1)) for n, r in original.items()},
        costs,
        budget,
        min_ranks=floors,
    )
    assert ranks == {"a": 5, "b": 2, "c": 1}
    assert sum(costs[n] * ranks[n] for n in ranks) <= budget


@pytest.mark.parametrize(
    "spectra,costs,budget,floors",
    [
        ({"a": [1]}, {"a": 1}, True, None),
        ({"a": [1]}, {"a": 1}, -1, None),
        ({"a": [1]}, {"b": 1}, 1, None),
        ({"a": [1]}, {"a": 0}, 1, None),
        ({"a": [1]}, {"a": True}, 1, None),
        ({"a": [1]}, {"a": 1.5}, 1, None),
        ({"a": [1]}, {"a": 1}, 1, {}),
        ({"a": [1]}, {"a": 1}, 1, {"a": 2}),
        ({"a": [1]}, {"a": 1}, 0, {"a": 1}),
        ({"a": [1]}, {"a": 1}, 1, {"a": True}),
        ({"a": [1, 2]}, {"a": 1}, 1, None),
        ({"a": [-1]}, {"a": 1}, 1, None),
        ({"a": [float("nan")]}, {"a": 1}, 1, None),
        ({"a": [float("inf")]}, {"a": 1}, 1, None),
        ({"a": [1e200]}, {"a": 1}, 1, None),
        ({"": [1]}, {"": 1}, 1, None),
    ],
)
def test_invalid_inputs(spectra, costs, budget, floors):
    with pytest.raises(ValueError):
        allocate_parameter_budget(spectra, costs, budget, min_ranks=floors)


def test_empty_and_zero_budget():
    assert allocate_parameter_budget({}, {}, 5) == {}
    assert allocate_parameter_budget({"a": []}, {"a": 2}, 0) == {"a": 0}
    assert allocate_parameter_budget({"a": [3, 2]}, {"a": 2}, 0) == {"a": 0}
