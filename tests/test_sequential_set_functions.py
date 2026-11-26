"""Incremental set queries, independent states, and sequential evaluations."""

from unittest.mock import patch

import pytest
import torch

from llm_quick_check.attacks.submodular_utils import (
    QuadraticSetFn,
    SequentialSetFunction,
    SetFunctionState,
)


class SequentialQuadratic(SequentialSetFunction):
    """Exercise the default full-evaluation implementation."""

    def __init__(self):
        super().__init__(2, 2, torch.device("cpu"))
        self.fn = QuadraticSetFn(torch.tensor([
            [2., -1., 0.5, 2.],
            [-1., 4., -2., 1.],
            [0.5, -2., -3., 0.25],
            [2., 1., 0.25, 1.],
        ], dtype=torch.float64), self.n, self.b)

    def _eval_batch(self, sets):
        values, _ = self.fn.eval_batch(sets)
        return values, 11 * len(sets)


class CachedQuadratic(SequentialQuadratic):
    """Exercise subclass caches using Q @ 1_S for incremental evaluation."""

    def eval_state(self, S):
        state, flops = super().eval_state(S)
        idx = state.S[0] * self.b + state.S[1]
        cache = self.fn.Q[:, idx].sum(dim=1)
        return SetFunctionState(state.S, state.value, cache), flops

    def _eval_move(self, state, u, sign):
        row, col = u
        idx = row * self.b + col
        value = state.value + sign * state.cache[idx] + 0.5 * self.fn.Q[idx, idx]
        return value, 3

    def eval_add(self, state, u):
        return self._eval_move(state, u, 1)

    def eval_remove(self, state, u):
        return self._eval_move(state, u, -1)

    def add(self, state, u):
        super().add(state, u)
        state.cache += self.fn.Q[:, u[0] * self.b + u[1]]

    def remove(self, state, u):
        super().remove(state, u)
        state.cache -= self.fn.Q[:, u[0] * self.b + u[1]]


@pytest.mark.parametrize("cls", [SequentialQuadratic, CachedQuadratic])
def test_queries_do_not_mutate_states_and_acceptance_does_not_evaluate(cls):
    fn = cls()
    empty = (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    full = (torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 0, 1]))
    lower, flops = fn.eval_state(empty)
    upper, _ = fn.eval_state(full)
    assert flops == 11
    original_upper = upper.value.clone()
    original_cache = upper.cache.clone() if upper.cache is not None else None

    # Queries must not initialize candidate states or caches.
    with patch.object(fn, "eval_state", side_effect=AssertionError("query created a state")):
        added, add_flops = fn.eval_add(lower, (1, 0))
        removed, remove_flops = fn.eval_remove(upper, (1, 0))
        alternative, _ = fn.eval_remove(upper, (0, 1))

    assert add_flops == remove_flops == (3 if cls is CachedQuadratic else 11)
    for value, S in [
        (added, (torch.tensor([1]), torch.tensor([0]))),
        (removed, (torch.tensor([0, 0, 1]), torch.tensor([0, 1, 1]))),
        (alternative, (torch.tensor([0, 1, 1]), torch.tensor([0, 0, 1]))),
    ]:
        expected, _ = fn.eval_single(S)
        torch.testing.assert_close(value, expected)
        assert value.dtype == torch.float64 and value.ndim == 0
    assert lower.S[0].numel() == 0 and lower.value == 0
    assert upper.S[0].numel() == 4
    torch.testing.assert_close(upper.value, original_upper)
    if original_cache is not None:
        torch.testing.assert_close(upper.cache, original_cache)
        torch.testing.assert_close(lower.cache, torch.zeros_like(lower.cache))

    # Inputs are retained without copying and must be treated as read-only.
    assert lower.S is empty
    assert upper.S is full
    torch.testing.assert_close(upper.S[0], torch.tensor([0, 0, 1, 1]))

    # Accept the addition only, without evaluating or implicitly changing value.
    with patch.object(fn, "_eval_batch", side_effect=AssertionError("update evaluated the function")):
        assert fn.add(lower, (1, 0)) is None
    assert lower.value == 0
    lower.value = added
    assert upper.S is full
    if original_cache is not None:
        torch.testing.assert_close(upper.cache, original_cache)

    # Exercise a later accepted removal, using the value already queried.
    value, _ = fn.eval_remove(lower, (1, 0))
    with patch.object(fn, "_eval_batch", side_effect=AssertionError("update evaluated the function")):
        assert fn.remove(lower, (1, 0)) is None
    torch.testing.assert_close(lower.value, added)
    lower.value = value
    assert lower.S[0].numel() == 0 and lower.value == 0
    if lower.cache is not None:
        torch.testing.assert_close(lower.cache, torch.zeros_like(lower.cache))
    torch.testing.assert_close(full[0], torch.tensor([0, 0, 1, 1]))


@pytest.mark.parametrize("cls", [SequentialQuadratic, CachedQuadratic])
def test_chain_and_removal_marginals_match_direct_evaluation(cls):
    fn = cls()
    order = torch.tensor([1, 0, 1, 0]), torch.tensor([0, 1, 1, 0])
    step_flops = 3 if cls is CachedQuadratic else 11
    for length in [0, 1, 3, 4]:
        partial_order = order[0][:length], order[1][:length]
        values, flops, auxiliary = fn.eval_chain(partial_order)
        expected, _ = fn.eval_batch([
            (order[0][:i], order[1][:i]) for i in range(1, length + 1)
        ])
        torch.testing.assert_close(values, expected)
        assert flops == (11 + (length - 1) * step_flops if length else 0)
        assert auxiliary is None

    marginals, flops = fn.get_singleton_removal_marginals()
    expected, _ = fn.fn.get_singleton_removal_marginals()
    torch.testing.assert_close(marginals, expected)
    assert flops == 11 + 4 * step_flops
    cached, flops = fn.get_singleton_removal_marginals()
    assert cached is marginals and flops == 0


@pytest.mark.parametrize("query", [False, True])
def test_default_queries_and_updates_reject_invalid_membership(query):
    fn = SequentialQuadratic()
    state, _ = fn.eval_state((torch.tensor([0]), torch.tensor([1])))
    with pytest.raises(AssertionError, match="must not belong"):
        (fn.eval_add if query else fn.add)(state, (0, 1))
    with pytest.raises(AssertionError, match="must belong"):
        (fn.eval_remove if query else fn.remove)(state, (1, 0))
