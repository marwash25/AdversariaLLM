"""Quadratic set functions checked against direct indicator-vector evaluation."""

from itertools import permutations
from unittest.mock import patch

import pytest
import torch

from llm_quick_check.attacks.submodular_utils import QuadraticSetFn


@pytest.mark.parametrize("shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_quadratic_evaluations_match_indicator_form(shape, dtype):
    n, b = shape
    m = n * b
    A = torch.randn(m, m, dtype=dtype, generator=torch.Generator().manual_seed(42))
    Q = A + A.T
    fn = QuadraticSetFn(Q, n=n, b=b)
    indicators = ((torch.arange(1 << m)[:, None] >> torch.arange(m)) & 1).double()
    sets = [x.reshape(n, b).nonzero(as_tuple=True) for x in indicators]
    expected = 0.5 * torch.einsum("bi,ij,bj->b", indicators, Q.double(), indicators)
    values, flops, auxiliary = fn.eval_batch(sets)
    assert auxiliary is None
    torch.testing.assert_close(values, expected)
    assert flops == 0 and values.dtype == torch.float64
    assert fn.eval_batch([])[0].shape == (0,)

    singletons, _ = fn.get_singleton_vals()
    removals, _ = fn.get_singleton_removal_marginals()
    singleton_masks = 1 << torch.arange(m)
    torch.testing.assert_close(singletons.flatten(), expected[singleton_masks])
    torch.testing.assert_close(removals.flatten(), expected[-1] - expected[(1 << m) - 1 - singleton_masks])

    # Every full order and all its partial chains, including the empty chain.
    for permutation in permutations(range(m)):
        idx = torch.tensor(permutation)
        for length in range(m + 1):
            prefix = idx[:length]
            chain_masks = (1 << prefix).cumsum(0)
            with patch.object(fn, "_eval_batch", side_effect=AssertionError("unexpected batch evaluation")):
                chain_values, flops, auxiliary = fn.eval_chain((prefix // b, prefix % b))
            torch.testing.assert_close(chain_values, expected[chain_masks])
            assert flops == 0 and auxiliary is None


@pytest.mark.parametrize("kind", ["mixed", "submodular", "positive", "increasing", "decreasing", "diagonal", "zero"])
def test_quadratic_properties_and_lipschitz_bound(kind):
    # Mixed signs cancel in every row, so singleton and removal marginals
    # alone would incorrectly give a zero Lipschitz bound.
    Q = torch.tensor([[0., 2., -2., 0.], [2., 0., 0., -2.],
                      [-2., 0., 0., 2.], [0., -2., 2., 0.]], dtype=torch.float64)
    if kind == "submodular":
        Q = -Q.abs()
        Q.fill_diagonal_(2.)
    elif kind == "positive":
        Q = Q.abs()
    elif kind == "increasing":
        Q.fill_diagonal_(4.)
    elif kind == "decreasing":
        Q.fill_diagonal_(-4.)
    elif kind == "diagonal":
        Q = torch.diag(torch.tensor([1., -2., 3., -4.], dtype=torch.float64))
    elif kind == "zero":
        Q.zero_()
    fn = QuadraticSetFn(Q, n=2, b=2)
    indicators = ((torch.arange(16)[:, None] >> torch.arange(4)) & 1).double()
    values = 0.5 * torch.einsum("bi,ij,bj->b", indicators, Q, indicators)
    marginals = [values[s | (1 << u)] - values[s]
                 for s in range(16) for u in range(4) if not s & (1 << u)]
    assert fn.is_non_decreasing == all(delta >= 0 for delta in marginals)
    assert fn.is_non_increasing == all(delta <= 0 for delta in marginals)
    assert fn.is_submodular == all(
        values[s | (1 << u)] + values[s | (1 << v)] >= values[s] + values[s | (1 << u) | (1 << v)]
        for s in range(16) for u in range(4) for v in range(u + 1, 4)
        if not s & ((1 << u) | (1 << v))
    )
    bound, flops = fn.lovasz_L_bound()
    assert flops == 0
    for permutation in permutations(range(4)):
        masks = (1 << torch.tensor(permutation)).cumsum(0)
        gradient = values[masks].diff(prepend=values.new_zeros(1))
        assert gradient.norm().item() <= bound + 1e-12
    with patch("torch.linalg.vector_norm", side_effect=AssertionError("unexpected recomputation")):
        assert fn.lovasz_L_bound() == (bound, 0)


@pytest.mark.parametrize("Q,expected", [
    # Submodular: the monotone bound can improve on the marginal norm.
    (torch.tensor([[2., -1.], [-1., 2.]]), 1.),
    (torch.diag(torch.tensor([2., 4.])), 5. ** 0.5),
    (torch.tensor([[2., -2.], [-2., 2.]]), 2. ** 0.5),
    # Non-submodular, increasing: either the default or quadratic bound wins.
    (torch.ones(2, 2), 2.),
    (torch.ones(6, 6), 5.5 * 6. ** 0.5),
    # Non-submodular, decreasing: exercise both possibilities as well.
    (torch.ones(2, 2) - 3 * torch.eye(2), 1.),
    (torch.ones(6, 6) - 13 * torch.eye(6), 6 * 6. ** 0.5),
])
def test_quadratic_selects_tighter_valid_lipschitz_bound(Q, expected):
    fn = QuadraticSetFn(Q, n=1, b=Q.shape[0])
    bound, flops = fn.lovasz_L_bound()
    assert bound == pytest.approx(expected) and flops == 0
    with patch.object(fn, "_eval_batch", side_effect=AssertionError("unexpected reevaluation")), \
         patch("torch.linalg.vector_norm", side_effect=AssertionError("unexpected recomputation")):
        assert fn.lovasz_L_bound() == (bound, 0)


def test_quadratic_computes_in_float64_before_cancellation():
    Q = torch.diag(torch.tensor([2. ** 25, 2., -(2. ** 25)], dtype=torch.float32))
    fn = QuadraticSetFn(Q, n=1, b=3)
    order = (torch.zeros(3, dtype=torch.long), torch.arange(3))
    assert fn.eval_single(order)[0].item() == 1.
    torch.testing.assert_close(
        fn.eval_chain(order)[0],
        torch.tensor([2. ** 24, 2. ** 24 + 1, 1.], dtype=torch.float64),
        rtol=0, atol=0,
    )


def test_quadratic_removals_preserve_diagonal_when_interactions_cancel():
    large = 2. ** 54
    Q = torch.tensor([[2., large, -large], [large, 0., 0.], [-large, 0., 0.]], dtype=torch.float64)
    fn = QuadraticSetFn(Q, n=1, b=3)
    # Combine the opposing interactions before adding the small diagonal term.
    torch.testing.assert_close(
        fn.get_singleton_removal_marginals()[0],
        torch.tensor([[1., large, -large]], dtype=torch.float64),
        rtol=0, atol=0,
    )


def test_quadratic_requires_symmetric_matrix_of_ground_set_size():
    with pytest.raises(AssertionError, match="shape"):
        QuadraticSetFn(torch.eye(3), n=2, b=2)
    with pytest.raises(AssertionError, match="symmetric"):
        QuadraticSetFn(torch.tensor([[0., 1.], [0., 0.]]), n=1, b=2)
