"""Weighted cuts checked against direct sums over crossing edges."""

from itertools import permutations

import pytest
import torch

from llm_quick_check.attacks.submodular_utils import WeightedCutSetFn


@pytest.mark.parametrize("shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["positive", "negative", "mixed", "zero"])
def test_weighted_cut_evaluations_and_properties(shape, dtype, kind):
    n, b = shape
    m = n * b
    A = torch.randn(m, m, dtype=dtype, generator=torch.Generator().manual_seed(42))
    Q = A + A.T
    Q.fill_diagonal_(0)
    if kind == "positive":
        Q = Q.abs()
    elif kind == "negative":
        Q = -Q.abs()
    elif kind == "zero":
        Q.zero_()
    original = Q.clone()
    fn = WeightedCutSetFn(Q, n=n, b=b)
    torch.testing.assert_close(Q, original, rtol=0, atol=0)

    indicators = ((torch.arange(1 << m)[:, None] >> torch.arange(m)) & 1).bool()
    sets = [x.reshape(n, b).nonzero(as_tuple=True) for x in indicators]
    expected = torch.stack([0.5 * Q.double()[x][:, ~x].sum() for x in indicators])
    values, flops, auxiliary = fn.eval_batch(sets)
    assert auxiliary is None
    torch.testing.assert_close(values, expected)
    torch.testing.assert_close(values, values.flip(0))  # F(S) = F(U minus S).
    assert values.dtype == torch.float64 and flops == 0
    assert fn.eval_batch([])[0].shape == (0,)

    singleton_masks = 1 << torch.arange(m)
    singletons, _ = fn.get_singleton_vals()
    removals, _ = fn.get_singleton_removal_marginals()
    torch.testing.assert_close(singletons.flatten(), expected[singleton_masks])
    torch.testing.assert_close(removals, -singletons)
    assert fn.is_submodular == bool((Q >= 0).all())
    # A normalized symmetric cut can be monotone only if it is identically zero.
    assert fn.is_non_decreasing == bool((Q == 0).all())
    assert fn.is_non_increasing == bool((Q == 0).all())

    bound, flops = fn.lovasz_L_bound()
    assert flops == 0
    for permutation in permutations(range(m)):
        idx = torch.tensor(permutation)
        for length in range(m + 1):
            prefix = idx[:length]
            masks = (1 << prefix).cumsum(0)
            chain, flops, auxiliary = fn.eval_chain((prefix // b, prefix % b))
            torch.testing.assert_close(chain, expected[masks])
            assert flops == 0 and auxiliary is None
        gradient = expected[masks].diff(prepend=expected.new_zeros(1))
        assert gradient.norm().item() <= bound + 1e-12
    assert fn.lovasz_L_bound() == (bound, 0)


def test_weighted_cut_sums_weights_in_float64():
    Q = torch.tensor([[0., 2. ** 25, 1.], [2. ** 25, 0., 0.], [1., 0., 0.]])
    fn = WeightedCutSetFn(Q, n=1, b=3)
    torch.testing.assert_close(
        fn.get_singleton_vals()[0],
        torch.tensor([[2. ** 24 + 0.5, 2. ** 24, 0.5]], dtype=torch.float64),
        rtol=0, atol=0,
    )


@pytest.mark.parametrize("Q,n,b,message", [
    (torch.zeros(3, 3), 2, 2, "shape"),
    (torch.tensor([[0., 1.], [0., 0.]]), 1, 2, "symmetric"),
    (torch.eye(2), 1, 2, "zero diagonal"),
])
def test_weighted_cut_requires_symmetric_zero_diagonal_weights(Q, n, b, message):
    with pytest.raises(AssertionError, match=message):
        WeightedCutSetFn(Q, n=n, b=b)
