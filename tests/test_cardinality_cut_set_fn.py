"""Cardinality cuts checked against the direct cardinality formula."""

from unittest.mock import patch

import pytest
import torch

from llm_quick_check.attacks.submodular_utils import CardinalityCutSetFn


@pytest.mark.parametrize("shape", [(1, 1), (2, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("alpha", [-1.3, 0., 1.3])
def test_cardinality_cut_values_properties_and_bound(shape, dtype, alpha):
    n, b = shape
    m = n * b
    coefficient = torch.tensor(alpha, dtype=dtype)
    fn = CardinalityCutSetFn(coefficient, n, b)
    a = coefficient.double()
    indicators = ((torch.arange(1 << m)[:, None] >> torch.arange(m)) & 1)
    sets = [x.reshape(shape).nonzero(as_tuple=True) for x in indicators]
    sizes = indicators.sum(dim=1).double()
    expected = 0.5 * a * sizes * (m - sizes)
    values, flops, auxiliary = fn.eval_batch(sets)
    assert auxiliary is None
    torch.testing.assert_close(values, expected)
    torch.testing.assert_close(values, values.flip(0))
    assert values.dtype == torch.float64 and flops == 0
    assert fn.eval_batch([])[0].shape == (0,)

    singleton_vals = (0.5 * a * (m - 1)).expand(shape)
    torch.testing.assert_close(fn.get_singleton_vals()[0], singleton_vals)
    torch.testing.assert_close(fn.get_singleton_removal_marginals()[0], -singleton_vals)
    is_zero = m == 1 or alpha == 0
    assert fn.is_submodular == (is_zero or alpha >= 0)
    assert fn.is_non_decreasing == is_zero
    assert fn.is_non_increasing == is_zero

    bound, flops = fn.lovasz_L_bound()
    assert flops == 0
    orders = [torch.arange(m), torch.arange(m).flip(0),
              torch.randperm(m, generator=torch.Generator().manual_seed(42))]
    for order in orders:
        for length in range(m + 1):
            prefix = order[:length]
            chain, flops, auxiliary = fn.eval_chain((prefix // b, prefix % b))
            k = torch.arange(1, length + 1, dtype=torch.float64)
            torch.testing.assert_close(chain, 0.5 * a * k * (m - k))
            assert flops == 0 and auxiliary is None
        gradient = chain.diff(prepend=chain.new_zeros(1))
        assert bound == pytest.approx(gradient.norm().item())

    with patch("torch.Tensor.item", side_effect=AssertionError("unexpected recomputation")):
        assert fn.lovasz_L_bound() == (bound, 0)


@pytest.mark.parametrize("alpha", [-0.1, 0.1])
def test_cardinality_cut_preserves_zero_and_small_cuts_near_full_set(alpha):
    fn = CardinalityCutSetFn(torch.tensor(alpha, dtype=torch.float64), n=1, b=1000)
    order = (torch.zeros(1000, dtype=torch.long), torch.arange(1000))
    chain, _, _ = fn.eval_chain(order)
    assert chain[-1].item() == 0.
    assert chain[-2].item() == chain[0].item()
    assert fn.eval_single(order)[0].item() == 0.
    almost_full = (order[0][:-1], order[1][:-1])
    assert fn.eval_single(almost_full)[0].item() == chain[0].item()


def test_cardinality_cut_requires_scalar_alpha():
    with pytest.raises(AssertionError, match="scalar"):
        CardinalityCutSetFn(torch.ones(2), n=2, b=3)
