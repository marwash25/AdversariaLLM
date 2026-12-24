"""Incremental set queries, independent states, and sequential evaluations."""

from unittest.mock import patch

import pytest
import torch

from llm_quick_check.attacks.submodular_utils import (
    CardinalityCutSetFn,
    LinearCombinationSetFn,
    ModularSetFn,
    QuadraticSetFn,
    SequentialSetFunction,
    SetFunctionState,
    WeightedCutSetFn,
    ZeroSetFn,
)
from llm_quick_check.attacks.submodular_utils.set_fn_instances import SquaredCardinalitySetFn


class SequentialQuadratic(SequentialSetFunction):
    """Exercise the default full-evaluation implementation."""

    def __init__(self, offset=0.):
        super().__init__(2, 2, torch.device("cpu"))
        self.offset = offset
        self.fn = QuadraticSetFn(torch.tensor([
            [2., -1., 0.5, 2.],
            [-1., 4., -2., 1.],
            [0.5, -2., -3., 0.25],
            [2., 1., 0.25, 1.],
        ], dtype=torch.float64), self.n, self.b)

    def _eval_batch(self, sets):
        values, _, _ = self.fn.eval_batch(sets)
        return values + self.offset, 11 * len(sets), None


class CachedQuadratic(SequentialQuadratic):
    """Exercise subclass caches using Q @ 1_S for incremental evaluation."""

    def init_state(self, S, F_S=None):
        state, flops = super().init_state(S, F_S=F_S)
        idx = state.S[0] * self.b + state.S[1]
        cache = self.fn.Q[:, idx].sum(dim=1)
        # Distinct test cost verifies that initialization work is counted.
        return SetFunctionState(state.S, state.value, cache), flops + 7

    def _eval_move(self, state, u, sign):
        row, col = u
        idx = row * self.b + col
        marginal = sign * state.cache[idx] + 0.5 * self.fn.Q[idx, idx]
        return marginal, 3

    def add_marginal(self, state, u):
        return self._eval_move(state, u, 1)

    def remove_marginal(self, state, u):
        return self._eval_move(state, u, -1)

    def add(self, state, u, marginal):
        super().add(state, u, marginal)
        state.cache += self.fn.Q[:, u[0] * self.b + u[1]]

    def remove(self, state, u, marginal):
        super().remove(state, u, marginal)
        state.cache -= self.fn.Q[:, u[0] * self.b + u[1]]


@pytest.mark.parametrize("cls", [SequentialQuadratic, CachedQuadratic])
@pytest.mark.parametrize("offset", [0., 13.25])
def test_queries_do_not_mutate_states_and_acceptance_does_not_evaluate(cls, offset):
    fn = cls(offset)
    empty = (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    full = (torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1]))
    with patch.object(fn, "_eval_batch", wraps=fn._eval_batch) as evaluate:
        lower, flops = fn.init_state(empty)
        upper, _ = fn.init_state(full)
    assert evaluate.call_count == 2
    assert flops == (18 if cls is CachedQuadratic else 11)
    lower_value = lower.value.clone()
    upper_value = upper.value.clone()
    original_cache = upper.cache.clone() if upper.cache is not None else None

    # Queries must not initialize candidate states or caches.
    with patch.object(fn, "init_state", side_effect=AssertionError("query created a state")):
        added, add_flops = fn.add_marginal(lower, (1, 0))
        removed, remove_flops = fn.remove_marginal(upper, (1, 0))
        alternative, _ = fn.remove_marginal(upper, (0, 1))

    assert add_flops == remove_flops == (3 if cls is CachedQuadratic else 11)
    for marginal, previous_value, S in [
        (added, lower_value, (torch.tensor([1]), torch.tensor([0]))),
        (removed, upper_value, (torch.tensor([0, 0, 1]), torch.tensor([0, 1, 1]))),
        (alternative, upper_value, (torch.tensor([0, 1, 1]), torch.tensor([0, 0, 1]))),
    ]:
        expected, _ = fn.eval_single(S)
        torch.testing.assert_close(marginal, expected - previous_value)
        assert marginal.dtype == torch.float64 and marginal.ndim == 0
    torch.testing.assert_close(lower.value, lower_value)
    torch.testing.assert_close(upper.value, upper_value)
    assert lower.S[0].numel() == 0
    assert upper.S[0].numel() == 4
    if original_cache is not None:
        torch.testing.assert_close(upper.cache, original_cache)
        torch.testing.assert_close(lower.cache, torch.zeros_like(lower.cache))

    # Inputs are retained without copying and must be treated as read-only.
    assert lower.S is empty
    assert upper.S is full
    torch.testing.assert_close(upper.S[0], torch.tensor([0, 0, 1, 1]))

    # Accept a negative addition marginal without reevaluating the objective.
    assert added < 0
    with patch.object(fn, "_eval_batch", side_effect=AssertionError("update evaluated the function")):
        assert fn.add(lower, (1, 0), added) is None
    expected, _ = fn.eval_single(lower.S)
    torch.testing.assert_close(lower.value, expected)
    torch.testing.assert_close(lower.value, lower_value + added)
    torch.testing.assert_close(upper.value, upper_value)
    assert upper.S is full
    if original_cache is not None:
        torch.testing.assert_close(upper.cache, original_cache)

    # Exercise a later accepted removal, using the marginal already queried.
    marginal, _ = fn.remove_marginal(lower, (1, 0))
    torch.testing.assert_close(marginal, -added)
    with patch.object(fn, "_eval_batch", side_effect=AssertionError("update evaluated the function")):
        assert fn.remove(lower, (1, 0), marginal) is None
    assert lower.S[0].numel() == 0 and lower.value == offset
    if lower.cache is not None:
        torch.testing.assert_close(lower.cache, torch.zeros_like(lower.cache))
    torch.testing.assert_close(full[0], torch.tensor([0, 0, 1, 1]))


@pytest.mark.parametrize("cls", [SequentialQuadratic, CachedQuadratic])
@pytest.mark.parametrize("offset", [0., 13.25])
def test_chain_and_removal_marginals_match_direct_evaluation(cls, offset):
    fn = cls(offset)
    order = torch.tensor([1, 0, 1, 0]), torch.tensor([0, 1, 1, 0])
    step_flops = 3 if cls is CachedQuadratic else 11
    init_flops = 18 if cls is CachedQuadratic else 11
    for length in [0, 1, 3, 4]:
        partial_order = order[0][:length], order[1][:length]
        values, flops, auxiliary = fn.eval_chain(partial_order)
        expected, _, _ = fn.eval_batch([
            (order[0][:i], order[1][:i]) for i in range(1, length + 1)
        ])
        torch.testing.assert_close(values, expected)
        assert flops == (init_flops + (length - 1) * step_flops if length else 0)
        assert auxiliary is None

    with patch.object(fn, "init_state", wraps=fn.init_state) as initialize:
        marginals, flops = fn.get_singleton_removal_marginals()
    assert initialize.call_count == 1
    expected, _ = fn.fn.get_singleton_removal_marginals()
    torch.testing.assert_close(marginals, expected)
    assert flops == init_flops + 4 * step_flops
    # The public singleton-removal convention remains old value minus new value.
    full = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1])
    state, _ = fn.init_state(full)
    for row in range(fn.n):
        for col in range(fn.b):
            marginal, _ = fn.remove_marginal(state, (row, col))
            torch.testing.assert_close(marginals[row, col], -marginal)
    cached, flops = fn.get_singleton_removal_marginals()
    assert cached is marginals and flops == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_chain_and_removal_marginals_preserve_objective_dtype(dtype):
    class Cardinality(SequentialSetFunction):
        def _eval_batch(self, sets):
            values = torch.tensor([rows.numel() for rows, _ in sets], dtype=self.dtype, device=self.device)
            return values, 0, None

    fn = Cardinality(1, 2, torch.device("cpu"), dtype=dtype)
    empty = torch.empty(0, dtype=torch.long)
    assert fn.eval_chain((empty, empty))[0].dtype == fn.eval_batch([])[0].dtype == dtype
    values, _, _ = fn.eval_chain((torch.tensor([0, 0]), torch.tensor([1, 0])))
    marginals, _ = fn.get_singleton_removal_marginals()
    torch.testing.assert_close(values, torch.tensor([1., 2.], dtype=dtype))
    torch.testing.assert_close(marginals, torch.ones(1, 2, dtype=dtype))


@pytest.mark.parametrize("cls", [SequentialQuadratic, CachedQuadratic])
@pytest.mark.parametrize("size", [0, 2, 4])
def test_neighbor_queries_use_one_state_and_preserve_S(cls, size):
    fn = cls()
    S = torch.tensor([1, 0, 1, 0])[:size], torch.tensor([1, 0, 0, 1])[:size]
    original = S[0].clone(), S[1].clone()
    expected, _, _ = fn.eval_batch([fn._neighbor(S, i) for i in range(4)])
    with patch.object(fn, "init_state", wraps=fn.init_state) as initialize:
        values, flops, auxiliary = fn._eval_neighbors(S)
    torch.testing.assert_close(values, expected)
    assert auxiliary is None and initialize.call_count == 1
    assert flops == (18 + 4 * 3 if cls is CachedQuadratic else 11 + 4 * 11)
    torch.testing.assert_close(S, original)

    F_S, _ = fn.eval_single(S)
    best, filtered, cached_flops = fn.get_best_neighbors(S, lambda _: [1], F_S=F_S.item())
    assert best[0] == expected.min().item() and filtered[0] == expected[1].item()
    assert cached_flops == flops - 11  # Only the evaluation at S is skipped.

    for cached, cost in [(None, flops), (F_S, cached_flops)]:
        changes, query_flops, value = fn._eval_neighbor_marginals(S, F_S=cached, return_F_S=False)
        torch.testing.assert_close(changes.flatten(), expected - F_S)
        assert value is None and query_flops == cost


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cached_objective_reaches_neighbor_evaluation_as_scalar_tensor(dtype):
    weights = torch.tensor([[-1. - 2.**-40, 0.]], dtype=dtype)
    fn = ModularSetFn(weights, dtype=dtype)
    S = torch.tensor([0]), torch.tensor([0])
    F_S = weights[0, 0]
    for cached in (F_S.item(), F_S):
        with patch.object(fn, "_eval_neighbors", wraps=fn._eval_neighbors) as evaluate:
            best, _, _ = fn.get_best_neighbors(S, F_S=cached)
        value = evaluate.call_args.kwargs["F_S"]
        torch.testing.assert_close(value, F_S, rtol=0, atol=0)
        assert best[0] == F_S.item()


def test_cached_combination_skips_component_objectives():
    first = ModularSetFn(torch.tensor([[3., -1., 2.]]))
    second = ModularSetFn(torch.tensor([[1., 2., 4.]]))
    fn = LinearCombinationSetFn([first, second], [2., -1.])
    S = torch.tensor([0]), torch.tensor([0])
    expected, _, _ = fn._eval_neighbors(S)
    # Modular marginals only require indexing. Summing the selected weights computes F_i(S).
    with patch.object(torch.Tensor, "sum", side_effect=AssertionError("recomputed component objective")):
        values, flops, _ = fn._eval_neighbors(S, F_S=expected.new_tensor(5.))
    torch.testing.assert_close(values, expected)
    assert flops == 0


@pytest.mark.parametrize("query", [False, True])
def test_default_queries_and_updates_reject_invalid_membership(query):
    fn = SequentialQuadratic()
    state, _ = fn.init_state((torch.tensor([0]), torch.tensor([1])))
    marginal_args = () if query else (torch.tensor(0., dtype=torch.float64),)
    with pytest.raises(AssertionError, match="must not belong"):
        (fn.add_marginal if query else fn.add)(state, (0, 1), *marginal_args)
    with pytest.raises(AssertionError, match="must belong"):
        (fn.remove_marginal if query else fn.remove)(state, (1, 0), *marginal_args)


@pytest.mark.parametrize("kind", [
    "zero", "modular", "quadratic", "weighted_cut",
    "squared_positive", "squared_negative", "cut_positive", "cut_negative", "cut_zero",
])
@pytest.mark.parametrize("shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_instances_incremental_moves_match_all_subset_differences(kind, shape, dtype):
    n, b = shape
    size = n * b
    generator = torch.Generator().manual_seed(42)
    if kind == "zero":
        fn = ZeroSetFn(n, b, torch.device("cpu"))
    elif kind == "modular":
        fn = ModularSetFn(torch.randn(n, b, dtype=dtype, generator=generator))
    elif kind in ("quadratic", "weighted_cut"):
        A = torch.randn(size, size, dtype=dtype, generator=generator)
        Q = A + A.T
        if kind == "weighted_cut":
            Q.fill_diagonal_(0)
            fn = WeightedCutSetFn(Q, n, b)
        else:
            fn = QuadraticSetFn(Q, n, b)
    elif kind.startswith("cut_"):
        alpha = {"cut_positive": 1.5, "cut_negative": -1.5, "cut_zero": 0.}[kind]
        fn = CardinalityCutSetFn(torch.tensor(alpha, dtype=dtype), n, b)
    else:
        alpha = 1.5 if kind == "squared_positive" else -1.5
        fn = SquaredCardinalitySetFn(torch.tensor(alpha, dtype=dtype), n, b)
    assert isinstance(fn, SequentialSetFunction)

    indicators = ((torch.arange(1 << size)[:, None] >> torch.arange(size)) & 1).bool()
    sets = [mask.reshape(n, b).nonzero(as_tuple=True) for mask in indicators]
    values, _, _ = fn.eval_batch(sets)
    bits = 1 << torch.arange(size)
    for mask, S in enumerate(sets):
        expected_neighbors = values[mask ^ bits]
        marginals, flops, F_S = fn._eval_neighbor_marginals(S)
        torch.testing.assert_close(F_S, values[mask])
        torch.testing.assert_close(marginals, (expected_neighbors - values[mask]).reshape(n, b))
        assert flops == 0
        for cached in (None, F_S):
            changes, flops, skipped = fn._eval_neighbor_marginals(S, F_S=cached, return_F_S=False)
            torch.testing.assert_close(changes, marginals)
            assert skipped is None and flops == 0
        neighbors, flops, auxiliary = fn._eval_neighbors(S)
        torch.testing.assert_close(neighbors, expected_neighbors)
        assert flops == 0 and auxiliary is None

        state, _ = fn.init_state(S)
        assert state.cache is None
        for idx in range(size):
            u = divmod(idx, b)
            removing = bool(mask & (1 << idx))
            query = fn.remove_marginal if removing else fn.add_marginal
            update = fn.remove if removing else fn.add
            reverse_query = fn.add_marginal if removing else fn.remove_marginal
            reverse_update = fn.add if removing else fn.remove
            target = mask ^ (1 << idx)
            previous_S = state.S
            previous_value = state.value.clone()

            with patch.object(fn, "_eval_batch", side_effect=AssertionError("unexpected reevaluation")):
                # Specialized queries need neither candidate sets nor objective evaluations.
                with patch.object(fn, "add_to_set", side_effect=AssertionError("query built a set")), \
                     patch.object(fn, "remove_from_set", side_effect=AssertionError("query built a set")):
                    marginal, flops = query(state, u)
                assert flops == 0 and marginal.dtype == torch.float64 and marginal.ndim == 0
                torch.testing.assert_close(marginal, values[target] - values[mask])
                assert state.S is previous_S
                torch.testing.assert_close(state.value, previous_value)

                assert update(state, u, marginal) is None
                torch.testing.assert_close(state.value, values[target])
                actual_mask = torch.zeros((n, b), dtype=torch.bool)
                actual_mask[state.S] = True
                torch.testing.assert_close(actual_mask.flatten(), indicators[target])

                reverse, _ = reverse_query(state, u)
                torch.testing.assert_close(reverse, -marginal)
                reverse_update(state, u, reverse)
                torch.testing.assert_close(state.value, values[mask])


def test_quadratic_marginals_preserve_diagonal_when_interactions_cancel():
    large = 2. ** 54
    Q = torch.tensor([[2., large, -large], [large, 0., 0.], [-large, 0., 0.]], dtype=torch.float64)
    fn = QuadraticSetFn(Q, n=1, b=3)
    partial, _ = fn.init_state((torch.tensor([0, 0]), torch.tensor([1, 2])))
    full, _ = fn.init_state((torch.tensor([0, 0, 0]), torch.tensor([0, 1, 2])))
    assert fn.add_marginal(partial, (0, 0))[0].item() == 1.
    assert fn.remove_marginal(full, (0, 0))[0].item() == -1.
    assert fn._eval_neighbor_marginals(partial.S)[0][0, 0].item() == 1.
    assert fn._eval_neighbor_marginals(full.S)[0][0, 0].item() == -1.
