"""Evaluation precision and cancellation-sensitive DSM calculations."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from llm_quick_check.attacks.dsm import compute_loss
from llm_quick_check.attacks.submodular_utils import (
    CallableLatticeFunction,
    EneReductionMap,
    LinearCombinationLatticeFn,
    LinearCombinationSetFn,
    ModularSetFn,
    SetFnReduction,
    SetFunction,
    pgm_lovasz_set,
    setfn_submodular_decomp,
)
from llm_quick_check.attacks.submodular_utils.lattice_fn_instances import (
    EmbeddingQuadraticLatticeFn,
    ModularLatticeFn,
    QuadraticLatticeFn,
)
from llm_quick_check.attacks.submodular_utils.lattice_functions import make_zero_lattice_fn
from llm_quick_check.attacks.submodular_utils.set_fn_instances import SquaredCardinalitySetFn


def test_modular_set_preserves_small_marginals_before_output_conversion():
    # Summing these float32 weights before converting to double loses the middle 1.
    weights = torch.tensor([[2. ** 24, 1., -(2. ** 24)]], dtype=torch.float32)
    fn = ModularSetFn(weights)
    order = (torch.zeros(3, dtype=torch.long), torch.arange(3))
    values, _, _ = fn.eval_chain(order)
    torch.testing.assert_close(
        values, torch.tensor([2. ** 24, 2. ** 24 + 1, 1.], dtype=torch.float64),
        rtol=0, atol=0,
    )
    assert fn.eval_single(order)[0].item() == 1.
    gradient, *_ = fn.subgradient_lovasz_extension(torch.tensor([[1., 0.5, 0.]]))
    torch.testing.assert_close(gradient, weights.double(), rtol=0, atol=0)
    for values, _ in (fn.get_singleton_vals(), fn.get_singleton_removal_marginals()):
        torch.testing.assert_close(values, weights.double(), rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["modular", "quadratic", "embedding_quadratic", "scalar_quadratic", "zero"])
def test_lattice_instances_compute_in_float64(kind):
    weights = torch.tensor([2. ** 24, 1., -(2. ** 24)], dtype=torch.float32)
    if kind == "modular":
        fn, expected = ModularLatticeFn(weights, k=4), 1.
    elif kind == "quadratic":
        fn, expected = QuadraticLatticeFn(torch.diag(weights), k=4), 0.5
    elif kind == "embedding_quadratic":
        fn = EmbeddingQuadraticLatticeFn(torch.diag(weights), torch.arange(4).float(), k=4)
        expected = 0.5
    elif kind == "scalar_quadratic":
        coefficient = torch.tensor(-0.51898, dtype=torch.float32)
        fn = QuadraticLatticeFn(coefficient, k=4, n=3)
        expected = 0.5 * coefficient.double().item() * 9
    else:
        fn, expected = make_zero_lattice_fn(k=4, n=3), 0.

    x = torch.ones(3, dtype=torch.long)
    value, _ = fn.eval_single(x)
    assert value.dtype == torch.float64
    assert value.item() == expected
    order = (torch.arange(3), torch.zeros(3, dtype=torch.long))
    map_weights = torch.tensor([1])
    chain_values, _, chain = fn.eval_chain(order, map_weights)
    batch_values, _ = fn.eval_batch(chain)
    torch.testing.assert_close(chain_values, batch_values, rtol=0, atol=0)
    values, _, neighbors = fn.eval_neighbors(x, map_weights)
    torch.testing.assert_close(values, fn.eval_batch(neighbors)[0], rtol=0, atol=0)
    marginals, _ = fn._eval_singletons_removal_marginals(map_weights)
    assert marginals.dtype == torch.float64
    empty = torch.empty(0, dtype=torch.long)
    assert fn.eval_batch(torch.empty((0, 3), dtype=torch.long))[0].dtype == torch.float64
    assert fn.eval_chain((empty, empty), map_weights)[0].dtype == torch.float64
    assert fn.eval_neighbors(x, torch.tensor([4]))[0].dtype == torch.float64


@pytest.mark.parametrize("kind", ["modular", "cardinality", "reduction"])
def test_set_evaluation_paths_return_float64(kind):
    if kind == "modular":
        fn = ModularSetFn(torch.ones(2, 2, dtype=torch.float32))
    elif kind == "cardinality":
        fn = SquaredCardinalitySetFn(torch.tensor(-0.51898, dtype=torch.float32), 2, 2)
    else:
        fn = SetFnReduction(
            lambda x: (x.double().square().sum(dim=1), 0),
            EneReductionMap(k=3, n=2, device=torch.device("cpu")),
        )
    order = (torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 1, 1]))
    empty = torch.empty(0, dtype=torch.long)
    for values in (
        fn.eval_single(order)[0], fn.eval_batch([order])[0], fn.eval_chain(order)[0],
        fn.get_singleton_vals()[0], fn.get_singleton_removal_marginals()[0],
        fn.eval_all_pairs()[0], fn.eval_batch([])[0], fn.eval_chain((empty, empty))[0],
    ):
        assert values.dtype == torch.float64


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_linear_combinations_preserve_float32_and_promote_mixed_values(dtype):
    first = CallableLatticeFunction(2, 1, lambda x: (x[:, 0].float(), 3))
    second = CallableLatticeFunction(2, 1, lambda x: (x[:, 0].to(dtype), 5))
    mapping = EneReductionMap(2, 1, torch.device("cpu"))
    lattice = LinearCombinationLatticeFn([first, second], [2., -0.5])
    combined = LinearCombinationSetFn(
        [SetFnReduction(first, mapping), SetFnReduction(second, mapping)], [2., -0.5]
    )
    point = torch.tensor([1])
    S = (torch.tensor([0]), torch.tensor([0]))
    for value, flops in (lattice.eval_single(point), combined.eval_single(S)):
        torch.testing.assert_close(value, torch.tensor(1.5, dtype=dtype))
        assert flops == 8
    for values in (
        lattice.eval_chain(S, mapping.weights)[0], combined.eval_chain(S)[0],
        lattice.eval_neighbors(torch.tensor([0]), mapping.weights)[0],
    ):
        torch.testing.assert_close(values, torch.tensor([1.5], dtype=dtype))
    assert combined.get_best_neighbors(S)[0][0] == 0.


def test_float32_neighbors_preserve_precision_and_half_precision_is_rejected():
    lattice = CallableLatticeFunction(2, 1, lambda x: (x.float().sum(dim=1), 0))
    point = torch.tensor([1])
    assert lattice.eval_single(point)[0].dtype == torch.float32
    assert lattice.eval_neighbors(point, torch.tensor([1]))[0].dtype == torch.float32
    low_precision = CallableLatticeFunction(2, 1, lambda x: (x.half().sum(dim=1), 0))
    with pytest.raises(AssertionError, match="float32 or float64"):
        low_precision.eval_single(point)

    reduction = SetFnReduction(lattice, EneReductionMap(2, 1, torch.device("cpu")))
    good_set = ModularSetFn(torch.ones(1, 1))
    S = (torch.tensor([0]), torch.tensor([0]))
    assert reduction.eval_single(S)[0].dtype == torch.float32
    assert reduction._eval_neighbors(S)[0].dtype == torch.float32

    class HalfPrecisionSetFunction(SetFunction):
        def _eval_batch(self, sets):
            return torch.ones(len(sets), dtype=torch.float16), 0, None

    low_precision_set = HalfPrecisionSetFunction(1, 1, torch.device("cpu"))
    for evaluate in (low_precision_set.eval_single, low_precision_set.get_best_neighbors):
        with pytest.raises(AssertionError, match="float32 or float64"):
            evaluate(S)

    # The mixin must reject the component even though the sum would promote to double.
    mixed = LinearCombinationSetFn([good_set, low_precision_set], [1., 1.])
    for evaluate in (mixed.eval_single, mixed.eval_chain, mixed.get_best_neighbors):
        with pytest.raises(AssertionError, match="float32 or float64"):
            evaluate(S)


@pytest.mark.parametrize("binary", [False, True])
def test_dca_surrogate_is_tight_with_large_quadratic_cancellation(binary):
    F = ModularSetFn(torch.full((20, 26), 0.001234567, dtype=torch.float32))
    G, H = setfn_submodular_decomp(F, torch.tensor(-0.51898, dtype=torch.float32))
    X = torch.linspace(0.9, 0.1, 520, dtype=torch.float64).reshape(20, 26)
    if binary:
        X = torch.zeros((20, 26), dtype=torch.long)
        X[:, :10] = 1
    s = H.subgradient_lovasz_extension(X)[0]
    upper = LinearCombinationSetFn([G, ModularSetFn(s)], [1., -1.], is_submodular=True)
    result = pgm_lovasz_set(upper, X, num_steps=1, L=1., enable_trimming=False)
    expected = F.lovasz_extension(X.double())
    # The original float32 implementation differed by about 1.6e-4 at the binary point.
    assert abs(result[4][0] - expected) < 1e-9
    assert upper.subgradient_lovasz_extension(X)[0].dtype == torch.float64
    assert abs((G.eval_single(X.nonzero(as_tuple=True))[0] - H.eval_single(X.nonzero(as_tuple=True))[0]
                - F.eval_single(X.nonzero(as_tuple=True))[0]).item()) < 1e-9


def test_model_loss_uses_float32_cross_entropy_and_float64_function_arithmetic():
    logits = torch.arange(24, dtype=torch.bfloat16).reshape(2, 4, 3) / 7
    model = SimpleNamespace(device=torch.device("cpu"))
    forward = lambda input_ids: SimpleNamespace(logits=logits)
    tokens = torch.tensor([0, 1, 2, 0])
    attack_mask = torch.tensor([False, True, False, False])
    target_mask = torch.tensor([False, True, True, False])
    original_ce = torch.nn.functional.cross_entropy
    with patch("llm_quick_check.attacks.dsm.get_flops", return_value=123), \
         patch("torch.nn.functional.cross_entropy", wraps=original_ce) as ce:
        # A callable model stub keeps the test independent of checkpoints and GPUs.
        class Model:
            device = model.device

            __call__ = staticmethod(forward)

        values, flops = compute_loss(
            Model(), torch.tensor([[1], [2]]), tokens, target_mask, attack_mask, lm_reg_weight=0.1,
        )
    assert values.dtype == torch.float64 and flops.tolist() == [123., 123.]
    assert ce.call_count == 2
    assert all(call.args[0].dtype == torch.float32 for call in ce.call_args_list)
    target_loss, reg_loss = [original_ce(*call.args, **call.kwargs) for call in ce.call_args_list]
    expected = target_loss.view(2, -1).mean(-1).double() + 0.1 * reg_loss.view(2, -1).mean(-1).double()
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
