"""Pair interactions and their coordinate-wise maxima at zero."""

import pytest
import torch

from llm_quick_check.attacks.submodular_utils import EneReductionMap, SetFnReduction


def make_reduction(k=5, n=2):
    def polynomial(x):
        x = x.double()
        values = x[:, 0] ** 3
        if n == 2:
            values = values - 2 * x[:, 1] ** 3 - x[:, 0] * x[:, 1] ** 2
        return values, 7 * len(x)

    return SetFnReduction(polynomial, EneReductionMap(k, n, torch.device("cpu")))


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("maximize_over_weights", [False, True])
def test_hessian_matches_polynomial_interactions(normalized, maximize_over_weights, tmp_path):
    fn = make_reduction()
    weights = fn.map.weights.tolist()
    nb = fn.n * fn.b
    expected = torch.zeros((nb, nb), dtype=torch.float64)
    for u1 in range(nb):
        i1, j1 = divmod(u1, fn.b)
        a = weights[j1]
        for u2 in range(u1 + 1, nb):
            i2, j2 = divmod(u2, fn.b)
            b = weights[j2]
            # Analytic differences of x0^3 - 2*x1^3 - x0*x1^2.
            if i1 == i2:
                value = 3 * a * b * (a + b) * (1 if i1 == 0 else -2)
            else:
                value = -a * b ** 2
            if normalized:
                value /= a * b
            expected[u1, u2] = expected[u2, u1] = value

    if maximize_over_weights:
        # Self-pairs are excluded from the coordinate-wise maximum.
        expected.fill_diagonal_(-float("inf"))
        expected = expected.reshape(fn.n, fn.b, fn.n, fn.b).amax(dim=(1, 3))

    save_file = tmp_path / "hessian.pt"
    actual, flops, elapsed = fn.hessian_upperbd_at_zero(
        normalize=normalized, maximize_over_weights=maximize_over_weights,
        save_file=save_file,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert flops == 7 * (nb + nb * (nb - 1) // 2)
    assert elapsed >= 0
    saved = torch.load(save_file, weights_only=True)
    torch.testing.assert_close(saved["hessian_upperbd"], expected)
    assert saved["maximize_over_weights"] == maximize_over_weights
    assert saved["normalized"] == normalized

    cached, cached_flops, _ = fn.hessian_upperbd_at_zero(
        normalize=normalized, maximize_over_weights=maximize_over_weights,
    )
    torch.testing.assert_close(cached, expected)
    assert cached_flops == 7 * nb * (nb - 1) // 2
    if maximize_over_weights:
        default, _, _ = fn.hessian_upperbd_at_zero(normalize=normalized)
        torch.testing.assert_close(default, expected)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("maximize_over_weights", [False, True])
def test_single_ground_element_has_no_pair_interactions(normalized, maximize_over_weights):
    fn = make_reduction(k=2, n=1)
    actual, flops, elapsed = fn.hessian_upperbd_at_zero(
        normalize=normalized, maximize_over_weights=maximize_over_weights,
    )
    torch.testing.assert_close(actual, torch.zeros((1, 1), dtype=torch.float64))
    assert flops == 0
    assert elapsed == 0
