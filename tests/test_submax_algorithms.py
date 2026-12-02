"""Double-greedy decisions, batched reduction evaluation, and histories."""

from itertools import combinations
from unittest.mock import patch

import pytest
import torch

from llm_quick_check.attacks.submodular_utils import (
    EneReductionMap,
    EneSubmodularSetFnReduction,
    SetFnReduction,
    double_greedy,
    double_greedy_trials,
    make_lattice_filter,
)
from llm_quick_check.attacks.submodular_utils.setfn_reductions import BinaryRepresentationMap
from llm_quick_check.attacks.submodular_utils import submax_algorithms


def table_reduction(table, n, b):
    """Represent an arbitrary small set function through a bijective binary map."""
    reduction_map = BinaryRepresentationMap(k=2**b, n=n, device=torch.device("cpu"))

    def objective(x):
        sets = reduction_map.ints2set(x)
        values = [table[flat_set(S, b)] for S in sets]
        return torch.tensor(values, dtype=torch.float64), 7 * len(sets)

    return SetFnReduction(objective, reduction_map)


def flat_set(S, b):
    return frozenset((S[0] * b + S[1]).tolist())


@pytest.mark.parametrize("randomized", [0, 1])
@pytest.mark.parametrize("use_filter", [False, True])
def test_matches_direct_double_greedy_reference(randomized, use_filter):
    Q = torch.tensor([
        [4., -3., -1., 0.], [-3., 2., 0., -2.],
        [-1., 0., 6., -4.], [0., -2., -4., 8.],
    ], dtype=torch.float64)
    table = {}
    for size in range(5):
        for subset in combinations(range(4), size):
            table[frozenset(subset)] = sum(Q[i, j].item() / 2 for i in subset for j in subset)
    fn = table_reduction(table, 2, 2)
    draws = [0.9, 0.1, 0.7, 0.2]
    X, Y = frozenset(), frozenset(range(4))
    expected_sets = [max([X, Y], key=table.__getitem__)]
    for u, draw in enumerate(draws):
        a = table[X | {u}] - table[X]
        b = table[Y - {u}] - table[Y]
        if randomized:
            a, b = max(a, 0.), max(b, 0.)
            add = draw < (a / (a + b) if a + b else 1.)
        else:
            add = a >= b
        if add:
            X = X | {u}
        else:
            Y = Y - {u}
        expected_sets.append(max([X, Y], key=table.__getitem__))
    assert X == Y

    with patch("torch.rand", side_effect=[torch.tensor(draw) for draw in draws]) as random, \
         patch.object(fn, "eval_batch", wraps=fn.eval_batch) as evaluate, \
         patch.object(fn.map, "set2ints", wraps=fn.map.set2ints) as map_sets:
        result = double_greedy(
            fn, randomized, filter_lattice=(lambda point: [0]) if use_filter else None
        )
    assert evaluate.call_count == 5
    assert map_sets.call_count == evaluate.call_count
    assert all(len(call.args[0]) == 2 for call in evaluate.call_args_list)
    values, filtered, sets, times, flops, points = result
    assert random.call_count == (4 if randomized else 0)
    assert values == [table[S] for S in expected_sets]
    assert filtered == values
    if not use_filter:
        assert filtered is values
    assert [flat_set(S, 2) for S in sets] == expected_sets
    assert len(times) == len(flops) == 5 and all(t >= 0 for t in times)
    assert flops == [14] * 5
    torch.testing.assert_close(points, fn.map.set2ints(sets))


@pytest.mark.parametrize("randomized", [0, 1])
@pytest.mark.parametrize("offset", [0., 13.25])
def test_modular_optimum_zero_gain_ties_and_reproducibility(randomized, offset):
    weights = torch.tensor([2., -3., 0., 4.], dtype=torch.float64)
    fn = EneSubmodularSetFnReduction(
        lambda x: (x.double() @ weights + offset, 7 * len(x)),
        k=2, n=4, device=torch.device("cpu"),
    )
    torch.manual_seed(12)
    result = double_greedy(fn, randomized)
    torch.manual_seed(12)
    repeated = double_greedy(fn, randomized)
    assert result[0] == repeated[0]
    assert flat_set(result[2][-1], fn.b) == frozenset([0, 2, 3])
    assert fn.eval_single(result[2][-1])[0].item() == 6. + offset
    zero_fn = SetFnReduction(lambda x: (torch.zeros(len(x), dtype=torch.float64), 0), fn.map)
    zero = double_greedy(zero_fn, randomized)
    assert zero[0] == [0.] * 5
    assert flat_set(zero[2][-1], fn.b) == frozenset(range(4))


@pytest.mark.parametrize("draw, expected", [(0.65, {0}), (0.68, {1})])
def test_randomized_gain_probability(draw, expected):
    # a=1 and b=0.5 give probability 2/3.
    table = {frozenset(): 0., frozenset([0]): 1.,
             frozenset([1]): 0.5, frozenset([0, 1]): 0.}
    fn = table_reduction(table, 1, 2)
    with patch("torch.rand", return_value=torch.tensor(draw)):
        result = double_greedy(fn, 1)
    assert flat_set(result[2][-1], 2) == expected


@pytest.mark.parametrize("draws", [[0.1, 0.9, 0.9], [0.9, 0.1, 0.9], [0.9, 0.9, 0.1]])
@pytest.mark.parametrize("use_filter", [False, True])
def test_multiple_trials_return_only_winning_trial_results(draws, use_filter):
    table = {frozenset(): 0., frozenset([0]): 1.,
             frozenset([1]): 0.5, frozenset([0, 1]): 0.}
    fn = table_reduction(table, 1, 2)
    filter_lattice = (lambda point: [0] if point.item() != 1 else []) if use_filter else None
    trials = []
    single_trial = submax_algorithms.double_greedy

    def record_trial(*args):
        result = single_trial(*args)
        trials.append(result)
        return result

    # First draw chooses between the singleton optima; the second closes the pass.
    with patch("torch.rand", side_effect=[torch.tensor(d) for draw in draws for d in (draw, 0.5)]), \
         patch.object(submax_algorithms, "double_greedy", side_effect=record_trial), \
         patch.object(fn, "eval_batch", wraps=fn.eval_batch) as evaluate:
        result = double_greedy_trials(fn, filter_lattice=filter_lattice, num_trials=3)

    assert result[0] == [0., 1., 1.]
    if use_filter:
        # Keep the unfiltered winner even though another trial has a better valid value.
        assert result[1] == [0., 0., -float("inf")]
        assert result[2][-1] is None
        assert max(max(trial[1]) for trial in trials) == 0.5
    else:
        assert result[1] == result[0]
        assert flat_set(result[2][-1], 2) == {0}
    valid = [i for i, S in enumerate(result[2]) if S is not None]
    torch.testing.assert_close(result[5][valid], fn.map.set2ints([result[2][i] for i in valid]))
    assert len(trials) == 3 and evaluate.call_count == 9
    assert result[6] == draws.index(0.1)
    assert all(value is original for value, original in zip(result[:6], trials[result[6]]))  # Includes the winner's own times and FLOPs.
    assert result[4] == [14] * 3


def test_multiple_trials_keep_first_history_on_ties():
    table = {frozenset(): 0., frozenset([0]): 1.,
             frozenset([1]): 1., frozenset([0, 1]): 0.}
    fn = table_reduction(table, 1, 2)
    with patch("torch.rand", side_effect=[torch.tensor(d) for d in [0.1, 0.5, 0.9, 0.5]]):
        result = double_greedy_trials(fn, num_trials=2)
    assert flat_set(result[2][-1], 2) == {0}
    assert result[6] == 0


@pytest.mark.parametrize("randomized,num_trials", [(True, 0), (True, -1), (False, 2)])
def test_invalid_trial_counts_fail_before_evaluating(randomized, num_trials):
    fn = SetFnReduction(lambda x: (x.double().sum(dim=1), 0), BinaryRepresentationMap(
        k=2, n=1, device=torch.device("cpu")
    ))
    with patch.object(fn, "eval_batch", side_effect=AssertionError("unexpected evaluation")), \
         pytest.raises(AssertionError, match="num_trials"):
        double_greedy_trials(fn, randomized=randomized, num_trials=num_trials)


@pytest.mark.parametrize("randomized", [0, 1])
def test_negative_gains_preserve_candidate_values(randomized):
    # Non-submodular example: both first-step gains are negative.
    table = {frozenset(): 0., frozenset([0]): -2.,
             frozenset([1]): -3., frozenset([0, 1]): 0.}
    fn = table_reduction(table, 1, 2)
    result = double_greedy(fn, randomized)
    for S, value in zip(result[2], result[0]):
        assert fn.eval_single(S)[0].item() == value
    assert flat_set(result[2][-1], 2) == {0, 1}


@pytest.mark.parametrize("reject_all", [False, True])
def test_filtered_histories_preserve_sets_and_lattice_points(reject_all):
    reduction_map = EneReductionMap(k=3, n=1, device=torch.device("cpu"))
    fn = SetFnReduction(lambda x: (x[:, 0].double(), 7 * len(x)), reduction_map)

    def filter_lattice(point):
        return [0] if not reject_all and point[0] == 1 else []

    result = double_greedy(fn, 0, filter_lattice)
    values, filtered, sets, _, flops, points = result
    assert flops == [14] * 3
    assert points.shape == (3, 1) and points.dtype == torch.long
    for S, value, point in zip(sets, filtered, points):
        if S is None:
            assert value == -float("inf")
        else:
            torch.testing.assert_close(point, reduction_map.set2ints([S])[0])
            assert point.item() == 1
            assert fn.eval_single(S)[0].item() == value
    assert any(S is not None for S in sets) != reject_all


@pytest.mark.parametrize("randomized", [False, True])
@pytest.mark.parametrize("last_weight", [-4., 4.])
@pytest.mark.parametrize("size", [1, 4])
@pytest.mark.parametrize("reject_zero", [False, True])
def test_filtered_history_selects_best_eligible_set_and_only_filters_changes(randomized, last_weight, size, reject_zero):
    weights = ([3., -2., 1.] if size == 4 else []) + [last_weight]
    W = torch.tensor(weights, dtype=torch.float64)
    fn = EneSubmodularSetFnReduction(
        lambda x: (x.double() @ W, 7 * len(x)),
        k=2, n=size, device=torch.device("cpu"),
    )
    calls = []

    def filter_fn(points):
        assert points.shape == (1, size)
        assert points.any()
        calls.append([frozenset(point.nonzero().flatten().tolist()) for point in points])
        # Eligibility changes as elements are added or removed.
        sizes = points.sum(dim=1)
        eligible = sizes % 2 == 0
        return eligible.nonzero().flatten().tolist()

    filter_lattice = make_lattice_filter(filter_fn, filter_zero=reject_zero)
    values, filtered, sets, _, flops, points = double_greedy(fn, randomized, filter_lattice)

    # Select the best eligible endpoint at every iteration, while only checking
    # changed sets and reusing the unchanged set's result at the final step.
    X, Y = frozenset(), frozenset(range(size))
    endpoints = [(X, Y)]
    expected_calls = [[Y]]
    for i, weight in enumerate(weights):
        if weight > 0:
            X = X | {i}
            changed = X
        else:
            Y = Y - {i}
            changed = Y
        endpoints.append((X, Y))
        if i < size - 1:
            expected_calls.append([changed])
    assert X == Y
    assert calls == expected_calls
    assert flops == [14] * (size + 1)

    def objective(S):
        return sum(weights[i] for i in S)

    for t, pair in enumerate(endpoints):
        assert values[t] == max(map(objective, pair))
        eligible = [S for S in pair if (not reject_zero if not S else len(S) % 2 == 0)]
        if not eligible:
            assert filtered[t] == -float("inf") and sets[t] is None
        else:
            expected = max(eligible, key=objective)
            assert flat_set(sets[t], fn.b) == expected
            assert filtered[t] == objective(expected)
            torch.testing.assert_close(points[t], fn.map.set2ints([sets[t]])[0])


def test_wrapper_rejects_zero_and_reuses_final_empty_result():
    fn = EneSubmodularSetFnReduction(
        lambda x: (-x.double().sum(dim=1), 7 * len(x)),
        k=2, n=2, device=torch.device("cpu"),
    )
    values, filtered, sets, _, flops, points = double_greedy(
        fn, False, filter_lattice=make_lattice_filter(
            lambda points: list(range(len(points))), filter_zero=True
        )
    )
    assert values == [0., 0., 0.]
    assert filtered == [-2., -1., -float("inf")]
    assert [None if S is None else len(S[0]) for S in sets] == [2, 1, None]
    torch.testing.assert_close(points[:2], torch.tensor([[1, 1], [0, 1]]))
    assert flops == [14, 14, 14]


def test_lattice_filter_without_callback():
    assert make_lattice_filter() is None
    with pytest.raises(AssertionError, match="filter_zero requires filter_fn"):
        make_lattice_filter(None, filter_zero=True)


@pytest.mark.parametrize("filter_zero", [False, True])
def test_lattice_filter_maps_indices_and_handles_zero_separately(filter_zero):
    points = torch.tensor([[0, 0], [1, 0], [0, 0], [2, 1], [3, 0]])
    calls = []

    def filter_fn(nonzero_points):
        calls.append(nonzero_points)
        return [2, 0]  # Nonzero-batch indices, deliberately out of order.

    filter_lattice = make_lattice_filter(filter_fn, filter_zero)
    expected = [1, 4]
    if not filter_zero:
        expected = sorted([0, 2] + expected)
    assert filter_lattice(points) == expected
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], points[[1, 3, 4]])


@pytest.mark.parametrize("filter_zero", [False, True])
@pytest.mark.parametrize("batch_size", [0, 2])
def test_lattice_filter_skips_callback_for_only_zero_points(filter_zero, batch_size):
    def filter_fn(points):
        raise AssertionError("Zero points must not be passed to filter_fn")

    filter_lattice = make_lattice_filter(filter_fn, filter_zero)
    points = torch.zeros((batch_size, 2), dtype=torch.long)
    assert filter_lattice(points) == ([] if filter_zero else list(range(batch_size)))
