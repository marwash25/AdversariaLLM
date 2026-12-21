"""Evaluation precision and cancellation-sensitive DSM calculations."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from llm_quick_check.attacks.dsm import compute_loss
from llm_quick_check.attacks.submodular_utils import (
    CallableLatticeFunction,
    CardinalityCutSetFn,
    EneReductionMap,
    LinearCombinationLatticeFn,
    LinearCombinationSetFn,
    ModularSetFn,
    QuadraticSetFn,
    SetFnReduction,
    SetFunction,
    WeightedCutSetFn,
    dca_dsm,
    latticefn_dr_submodular_decomp,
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


def test_float32_functions_and_zero_decompositions_preserve_dtype():
    dtype = torch.float32
    weights = torch.tensor([1., 2.], dtype=torch.float64)
    Q = torch.diag(weights)
    mapping = EneReductionMap(k=2, n=2, device=torch.device("cpu"))
    bound = torch.tensor(0., dtype=torch.float64)
    order = (torch.arange(2), torch.zeros(2, dtype=torch.long))
    empty = torch.empty(0, dtype=torch.long)
    for lattice in (
        ModularLatticeFn(weights, k=2, dtype=dtype),
        QuadraticLatticeFn(Q, k=2, dtype=dtype),
        QuadraticLatticeFn(weights[0], k=2, n=2, dtype=dtype),
        EmbeddingQuadraticLatticeFn(Q, weights, k=2, dtype=dtype),
    ):
        G, H = latticefn_dr_submodular_decomp(lattice, bound)
        assert G.dtype == H.dtype == dtype
        assert H.eval_neighbors(torch.ones(2, dtype=torch.long), mapping.weights)[0].dtype == dtype
        reduction = SetFnReduction(G, mapping)
        assert reduction.dtype == reduction.eval_chain(order)[0].dtype == dtype
        assert reduction.eval_chain((empty, empty))[0].dtype == dtype

    cut_weights = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.float64)
    for fn in (
        ModularSetFn(weights[:, None], dtype=dtype),
        QuadraticSetFn(Q, 2, 1, dtype=dtype),
        WeightedCutSetFn(cut_weights, 2, 1, dtype=dtype),
        SquaredCardinalitySetFn(weights[0], 2, 1, dtype=dtype),
        CardinalityCutSetFn(weights[0], 2, 1, dtype=dtype),
    ):
        G, H = setfn_submodular_decomp(fn, bound)
        for component in (G, H):
            assert component.dtype == component.eval_batch([])[0].dtype == dtype
            assert component.get_singleton_vals()[0].dtype == dtype
            assert component.eval_chain(order)[0].dtype == dtype
            assert component.subgradient_lovasz_extension(weights[:, None])[0].dtype == dtype


@pytest.mark.parametrize("dtype,bound_dtype", [(torch.float32, torch.float64), (torch.float64, torch.float32)])
@pytest.mark.parametrize("matrix", [False, True])
def test_nonzero_decompositions_inherit_objective_dtype(dtype, bound_dtype, matrix):
    bound = torch.full((2, 2) if matrix else (), 0.5, dtype=bound_dtype)
    weights = torch.tensor([1., 2.], dtype=dtype)
    F = ModularSetFn(weights[:, None], dtype=dtype)
    order = (torch.arange(2), torch.zeros(2, dtype=torch.long))
    for use_cut in (False, True):
        G, H = setfn_submodular_decomp(F, -bound, use_cut=use_cut)
        assert G.dtype == H.dtype == F.dtype
        torch.testing.assert_close(G.eval_chain(order)[0] - H.eval_chain(order)[0], F.eval_chain(order)[0])

    lattice = ModularLatticeFn(weights, k=2, dtype=dtype)
    points = torch.tensor([[1, 0], [1, 1]])
    for projections in (None, torch.tensor([1., 3.], dtype=bound_dtype)):
        G, H = latticefn_dr_submodular_decomp(lattice, bound, projections)
        assert G.dtype == H.dtype == lattice.dtype
        torch.testing.assert_close(G(points)[0] - H(points)[0], lattice(points)[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_linear_combinations_preserve_float32_and_promote_mixed_values(dtype):
    first = CallableLatticeFunction(2, 1, lambda x: (x[:, 0].float(), 3), dtype=torch.float32)
    second = CallableLatticeFunction(2, 1, lambda x: (x[:, 0].to(dtype), 5), dtype=dtype)
    mapping = EneReductionMap(2, 1, torch.device("cpu"))
    lattice = LinearCombinationLatticeFn([first, second], [2., -0.5])
    combined = LinearCombinationSetFn(
        [SetFnReduction(first, mapping), SetFnReduction(second, mapping)], [2., -0.5]
    )
    assert lattice.dtype == combined.dtype == dtype
    assert lattice.eval_batch(torch.empty((0, 1), dtype=torch.long))[0].dtype == dtype
    assert combined.eval_batch([])[0].dtype == dtype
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


def test_mixed_sum_promotes_before_accumulating_float32_terms():
    # A float32 partial sum would lose the unit term before the final cancellation.
    first = ModularSetFn(torch.tensor([[2. ** 24]]), dtype=torch.float32)
    second = ModularSetFn(torch.tensor([[1.]]), dtype=torch.float32)
    third = ModularSetFn(torch.tensor([[-(2. ** 24)]]))
    combined = LinearCombinationSetFn([first, second, third], [1., 1., 1.])
    assert combined.eval_single((torch.tensor([0]), torch.tensor([0])))[0].item() == 1.


def test_callable_must_match_declared_dtype():
    fn = CallableLatticeFunction(2, 1, lambda x: (x[:, 0].double(), 0), dtype=torch.float32)
    with pytest.raises(AssertionError, match="expected torch.float32"):
        fn.eval_single(torch.tensor([1]))


def test_float32_neighbors_preserve_precision_and_half_precision_is_rejected():
    lattice = CallableLatticeFunction(2, 1, lambda x: (x.float().sum(dim=1), 0), dtype=torch.float32)
    point = torch.tensor([1])
    assert lattice.eval_single(point)[0].dtype == torch.float32
    assert lattice.eval_neighbors(point, torch.tensor([1]))[0].dtype == torch.float32
    low_precision = CallableLatticeFunction(2, 1, lambda x: (x.half().sum(dim=1), 0))
    with pytest.raises(AssertionError, match="torch.float16"):
        low_precision.eval_single(point)

    reduction = SetFnReduction(lattice, EneReductionMap(2, 1, torch.device("cpu")))
    S = (torch.tensor([0]), torch.tensor([0]))
    assert reduction.eval_single(S)[0].dtype == torch.float32
    assert reduction._eval_neighbors(S)[0].dtype == torch.float32

    class HalfPrecisionSetFunction(SetFunction):
        def _eval_batch(self, sets):
            return torch.ones(len(sets), dtype=torch.float16), 0, None

    low_precision_set = HalfPrecisionSetFunction(1, 1, torch.device("cpu"))
    for evaluate in (low_precision_set.eval_single, low_precision_set.eval_chain, low_precision_set.get_best_neighbors):
        with pytest.raises(AssertionError, match="torch.float16"):
            evaluate(S)


def test_zero_hessian_dca_preserves_float32_iterates():
    # The float32 marginals 10 and (0.3 - 10) do not sum exactly to 0.3.
    values = torch.tensor([0., -2.5, 10., 0.3], dtype=torch.float32)
    mapping = EneReductionMap(k=2, n=2, device=torch.device("cpu"))
    F = SetFnReduction(lambda x: (values[2 * x[:, 0] + x[:, 1]], 0), mapping, dtype=values.dtype)
    G, H = setfn_submodular_decomp(F, torch.tensor(0., dtype=torch.float64))
    assert G.dtype == H.dtype == torch.float32
    with patch.object(F, "subgradient_lovasz_extension", wraps=F.subgradient_lovasz_extension) as subgrad:
        result = dca_dsm(
            F, G, H, torch.tensor([1, 1]), num_outer_steps=2, num_inner_steps=2,
            inner_solver="pgm", L="normalize",
        )
    iterates = [call.args[0] for call in subgrad.call_args_list if call.args[0].is_floating_point()]
    assert iterates and all(X.dtype == torch.float32 for X in iterates)
    assert result[0][-1] == -2.5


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
