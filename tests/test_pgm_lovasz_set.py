"""Focused checks for generic PGM, cached auxiliary points, and DCA integration."""

from math import sqrt
from unittest.mock import patch

import pytest
import torch

from llm_quick_check.attacks.submodular_utils import (
    EneReductionMap,
    LinearCombinationSetFn,
    ModularSetFn,
    QuadraticLatticeFn,
    QuadraticSetFn,
    SetFnReduction,
    make_lattice_filter,
    make_lattice_prefix_filter,
    dca_dsm,
    pgm_lovasz_set,
    trim_ground_set,
)


def test_prefix_filter_without_callback():
    assert make_lattice_prefix_filter() is None
    with pytest.raises(AssertionError, match="filter_zero requires filter_fn"):
        make_lattice_prefix_filter(None, filter_zero=True)


@pytest.mark.parametrize("filter_zero", [False, True])
def test_lattice_filters_use_prefix_lengths_and_neighbor_row_indices(filter_zero):
    def retain(points):
        return (points[:, 0] == 2).nonzero().flatten().tolist()

    prefixes = make_lattice_prefix_filter(retain, filter_zero)
    neighbors = make_lattice_filter(retain, filter_zero)
    assert prefixes(torch.tensor([[1], [2]])) == ([2] if filter_zero else [0, 2])
    assert neighbors(torch.tensor([[2], [0]])) == ([0] if filter_zero else [0, 1])


def test_trimming_preserves_zero_marginals_and_updates_input():
    fn = ModularSetFn(torch.tensor([[-2., 0.], [3., -1.]], dtype=torch.float64))
    X_init = torch.full((2, 2), 0.4, dtype=torch.float64)
    X, flops = trim_ground_set(fn, X_init)
    torch.testing.assert_close(X, torch.tensor([[1., 0.4], [0., 1.]], dtype=torch.float64))
    assert X is X_init
    assert flops == 0


@pytest.mark.parametrize("L", [2., "L_bound", "normalize", "polyak"])
def test_pgm_step_offset_keeps_dual_averaging_local(L):
    # f(x) = -x has constant subgradient -1 and exact dual bound -1.
    fn = ModularSetFn(torch.tensor([[-1.]]))
    result = pgm_lovasz_set(
        fn, torch.zeros(1, 1), num_steps=2, L=L, enable_trimming=False, step_offset=3,
    )
    if L == "polyak":
        expected = [0., -1., -1.]
    else:
        scale = 1 / L if isinstance(L, float) else 1.
        expected = [0., -scale / sqrt(4), -scale * (1 / sqrt(4) + 1 / sqrt(5))]
    assert result[4] == pytest.approx(expected)
    assert result[5] == [0., 0., 0.]


@pytest.mark.parametrize("local_search", [False, True])
@pytest.mark.parametrize("estimate, final_value", [(None, 0.), (-1., -0.55)])
def test_pgm_polyak_target_and_dual_gap(local_search, estimate, final_value, caplog):
    # F(a, b) = 2a - b + ab has minimum -1, but the first dual value is 0.
    # From (0, 0.5) the next step along -(3, -1) gives (0.15, 0.45)
    # with the dual target or (0, 0.55) after projection with the true optimum.
    fn = QuadraticSetFn(torch.tensor([[4., 1.], [1., -2.]]), n=1, b=2)
    result = pgm_lovasz_set(
        fn, torch.tensor([[0.75, 0.5]]), num_steps=2, L="polyak",
        local_search=local_search, F_opt_estimate=estimate,
    )
    assert result[4] == pytest.approx([1.5, -0.5, final_value])
    assert result[5] == pytest.approx([0., -0.5, -1 / 3])
    assert ("Polyak step sizes may be negative" in caplog.text) == (estimate is None)


@pytest.mark.parametrize("L, final_value", [("polyak", 0.), ("normalize", -1.), ("L_bound", -1.), (2., -0.5)])
def test_pgm_only_polyak_uses_zero_estimate(L, final_value):
    fn = ModularSetFn(torch.tensor([[-1.]]))
    result = pgm_lovasz_set(
        fn, torch.zeros(1, 1), num_steps=1, L=L, enable_trimming=False, F_opt_estimate=0.,
    )
    assert result[4] == [0., final_value]


@pytest.mark.parametrize("weights, rounded_value, changed, boundary", [
    ([2., 2., 2., -1.], 0., 3, 1.),       # Add to the empty set.
    ([1., -2., -2., -2.], -5., 0, 0.),    # Remove from the full set.
    ([-2., 2., 1., -1.], -2., 3, 0.82),   # Add at the minimum inside the prefix.
    ([1., -3., 1., 2.], -2., 0, 0.29),    # Remove at the maximum outside the prefix.
])
def test_pgm_local_search_after_final_projection(weights, rounded_value, changed, boundary):
    W = torch.tensor(weights, dtype=torch.float64).reshape(2, 2)
    fn = ModularSetFn(W)
    X = torch.tensor([[0.8, 0.7], [0.3, 0.1]], dtype=torch.float64)
    with patch.object(fn, "get_best_neighbors", wraps=fn.get_best_neighbors) as search:
        result = pgm_lovasz_set(fn, X, num_steps=1, L=200., enable_trimming=False, local_search=True)

    search.assert_called_once()
    best, point, values, filtered, continuous, gaps, sets = result[:7]
    expected = X - 0.01 * W
    expected.flatten()[changed] = boundary
    torch.testing.assert_close(point, expected)
    assert continuous[-1] == pytest.approx((expected * W).sum().item())
    torch.testing.assert_close(best, (W < 0).nonzero(as_tuple=True))
    torch.testing.assert_close(sets[1], best)
    assert values == filtered == [rounded_value, rounded_value - 1.]
    assert gaps == [1., 0.]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("gain, accept", [(5e-7, False), (1e-6, False), (2e-6, True)])
def test_local_search_requires_improvement_above_tolerance(dtype, gain, accept):
    # Both chains round to the empty set. Adding the second element alone improves it by gain.
    weights = torch.tensor([1., -gain], dtype=dtype)
    mapping = EneReductionMap(k=2, n=2, device=torch.device("cpu"))
    F = SetFnReduction(lambda x: (x.to(dtype) @ weights, 0), mapping, dtype=dtype)
    F.is_submodular = True
    H = ModularSetFn(torch.zeros(2, 1), dtype=dtype)
    pgm = pgm_lovasz_set(
        F, torch.tensor([[0.8], [0.2]], dtype=dtype), num_steps=1, L=100.,
        enable_trimming=False, local_search=True,
    )
    dca = dca_dsm(
        F, F, H, torch.zeros(2, dtype=torch.long), num_outer_steps=1, num_inner_steps=0,
        inner_solver="pgm", L="normalize",
    )
    expected = [0., weights[1].item() if accept else 0.]
    assert pgm[2] == pgm[3] == expected
    assert dca[0] == dca[1] == expected


def test_pgm_prefers_first_adjusted_prefix_tied_with_best_neighbor():
    # ABC rounds to the full set. Removing A gives BC, but in the adjusted
    # order BCA the shorter prefix B has the same value as BC.
    def objective(x):
        a, b, c = x.double().T
        return -2 * b * (1 - a) - a * b * c, 0

    fn = SetFnReduction(objective, EneReductionMap(k=2, n=3, device=torch.device("cpu")))
    X = torch.tensor([[0.9], [0.6], [0.2]], dtype=torch.float64)
    result = pgm_lovasz_set(fn, X, num_steps=1, L=100., local_search=True)
    best, _, values, filtered, _, _, sets, _, _, best_x, points = result
    assert values == filtered == [-1., -2.]
    torch.testing.assert_close(best, (torch.tensor([1]), torch.tensor([0])))
    torch.testing.assert_close(sets[1], best)
    torch.testing.assert_close(best_x, torch.tensor([0, 1, 0]))
    torch.testing.assert_close(points[1], best_x)


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("dtype, diag", [(torch.float32, -1.), (torch.float64, -1.6)])
def test_pgm_zero_marginal_does_not_trigger_adjusted_chain(dtype, diag, combined):
    # ABC rounds to the full set. Removing A has zero marginal, but a fresh
    # sum for F(ABC) rounds below its chain value.
    Q = torch.tensor([[0.2, -0.1, 0.], [-0.1, -0.4, 0.], [0., 0., diag]], dtype=dtype)
    fn = QuadraticSetFn(Q, n=1, b=3, dtype=dtype)
    if combined:
        modular = ModularSetFn(torch.tensor([[0., -0.125, 0.]]), dtype=dtype)
        fn = LinearCombinationSetFn([fn, modular], [1., 2.])
    X = torch.tensor([[0.9, 0.6, 0.3]], dtype=dtype)
    with patch.object(fn, "subgradient_lovasz_extension", wraps=fn.subgradient_lovasz_extension) as subgradient:
        pgm_lovasz_set(fn, X, num_steps=2, L=100., enable_trimming=False, local_search=True)
    assert subgradient.call_count == 3  # Initialization and two projected steps.


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("prefixes, expected_cols", [(None, [1]), ([0, 1, 2, 3], [1]), ([2, 3], [1, 2])])
def test_pgm_prefers_eligible_adjusted_minimum_despite_neighbor_roundoff(dtype, prefixes, expected_cols):
    # B and BC tie on the adjusted chain, but removing A from ABC can
    # give BC a slightly lower value through floating-point roundoff.
    Q = torch.tensor([[0.4, 0., -0.1], [0., -0.4, -0.2], [-0.1, -0.2, 0.4]], dtype=dtype)
    fn = QuadraticSetFn(Q, n=1, b=3, dtype=dtype)
    X = torch.tensor([[0.9, 0.6, 0.3]], dtype=dtype)
    # All neighbors of ABC have size two, so even the size >= 2 filter keeps them all.
    result = pgm_lovasz_set(
        fn, X, num_steps=1, L=100., enable_trimming=False, local_search=True,
        filter_prefixes=None if prefixes is None else lambda _: prefixes,
        filter_neighbors=None if prefixes is None else lambda _: [0, 1, 2],
    )

    best, _, values, filtered, _, _, sets = result[:7]
    assert values == filtered
    torch.testing.assert_close(best, (torch.tensor([0]), torch.tensor([1])))
    assert sets[1][1].tolist() == expected_cols


@pytest.mark.parametrize("filter_name", ["filter_prefixes", "filter_neighbors"])
def test_pgm_local_search_requires_paired_filters(filter_name):
    fn = ModularSetFn(torch.zeros(1, 1))
    with pytest.raises(AssertionError, match="Provide both filters or neither"):
        pgm_lovasz_set(fn, torch.zeros(1, 1), num_steps=0, L=1., local_search=True, **{filter_name: lambda _: []})


@pytest.mark.parametrize("filter_fn", [None, lambda x: (x.sum(dim=1) == 3).nonzero().flatten().tolist()])
def test_pgm_local_search_uses_both_prefixes_and_projects_from_original_point(filter_fn):
    # Rounding order A, B, C, D. The best neighbor of A is AD, but the
    # adjusted greedy order A, D, B, C also evaluates the better prefix ADB.
    A, B, C, D = 2, 3, 0, 1

    def objective(x):
        a, b, c, d = x[:, [A, B, C, D]].double().T
        return -a - a * d * (1 - c) * (1 + 2 * b), 7 * len(x)

    fn = SetFnReduction(objective, EneReductionMap(k=2, n=4, device=torch.device("cpu")))
    X = torch.tensor([[0.5], [0.1], [0.8], [0.5]], dtype=torch.float64)
    # D wins ordinary ties over A, and B wins over C.
    priority = torch.tensor([[0], [3], [1], [2]])
    with patch.object(fn, "subgradient_lovasz_extension", wraps=fn.subgradient_lovasz_extension) as grad:
        result = pgm_lovasz_set(
            fn, X, num_steps=2, L=20., tie_break=priority, local_search=True,
            filter_prefixes=make_lattice_prefix_filter(filter_fn),
            filter_neighbors=make_lattice_filter(filter_fn),
        )

    best, point, values, filtered, continuous, _, sets, _, flops, best_x, points = result
    assert values == [-1., -4., -4.]
    assert flops == [28, 3 * 28, 3 * 28]
    assert grad.call_count == 5
    X1 = X.clone()
    X1[A] = 0.9
    X_tilde = X1.clone()
    X_tilde[D] = 0.9
    torch.testing.assert_close(point, X_tilde)
    torch.testing.assert_close(grad.call_args_list[2].args[0], X_tilde)
    s = torch.tensor([[3.], [-1.], [-1.], [-2.]], dtype=torch.float64)
    X2 = X1 - 0.1 / sqrt(2) * s
    torch.testing.assert_close(grad.call_args_list[3].args[0], X2)
    X2_tilde = X2.clone()
    X2_tilde[D] = X2[A]
    torch.testing.assert_close(grad.call_args_list[4].args[0], X2_tilde)
    assert continuous == pytest.approx([-0.8, -1.3, (X2_tilde * s).sum().item()])
    assert best[0].tolist() == [A, D, B]
    torch.testing.assert_close(best_x, torch.tensor([0, 1, 1, 1]))
    # Both adjusted chains expose the three-element prefix ADB.
    assert filtered == values
    for t in (1, 2):
        torch.testing.assert_close(sets[t], best)
        torch.testing.assert_close(points[t], best_x)


@pytest.mark.parametrize("weight_d", [2., 0., -2.])
def test_pgm_filtered_neighbor_requires_unfiltered_improvement(weight_d):
    # A is the best prefix. Only AB and AC are eligible, and AC is better.
    # AD improves on A only for negative weight_d and is never eligible.
    weights = torch.tensor([-5., 4., 1., weight_d], dtype=torch.float64)

    def objective(x):
        return x.double() @ weights, 7 * len(x)

    def retain(points):
        return ((points.sum(dim=1) == 2) & (points[:, 3] == 0)).nonzero().flatten().tolist()

    fn = SetFnReduction(objective, EneReductionMap(k=2, n=4, device=torch.device("cpu")))
    result = pgm_lovasz_set(
        fn, torch.tensor([[0.8], [0.6], [0.4], [0.2]]), num_steps=1, L=200., local_search=True,
        filter_prefixes=make_lattice_prefix_filter(retain, filter_zero=True),
        filter_neighbors=make_lattice_filter(retain, filter_zero=True),
    )

    assert result[2] == [-5., -5. + min(0., weight_d)]
    expected = torch.tensor([1, 0, 1, 0] if weight_d < 0 else [1, 1, 0, 0])
    assert result[3] == [-1., -4. if weight_d < 0 else -1.]
    torch.testing.assert_close(result[6][1][0], expected.nonzero().flatten())
    torch.testing.assert_close(result[10][1], expected)
    assert result[8] == [28, 84 if weight_d < 0 else 56]


def test_pgm_rejected_neighbors_do_not_replace_filtered_prefix():
    fn = ModularSetFn(torch.tensor([[2., -1.]]))
    result = pgm_lovasz_set(
        fn, torch.tensor([[0.9, 0.1]]), num_steps=1, L=100., enable_trimming=False,
        local_search=True, filter_prefixes=lambda _: [0], filter_neighbors=lambda _: [],
    )
    assert result[2] == [0., -1.]
    assert result[3] == [0., 0.]
    assert result[6][1][0].numel() == 0


@pytest.mark.parametrize("local_search", [False, True])
def test_pgm_local_search_keeps_rounding_order_on_ties(local_search):
    fn = ModularSetFn(torch.zeros(2, 2))
    with patch.object(fn, "get_best_neighbors", wraps=fn.get_best_neighbors) as search, \
         patch.object(fn, "eval_chain", wraps=fn.eval_chain) as chain:
        result = pgm_lovasz_set(
            fn, torch.ones(2, 2), num_steps=3, L=1., tie_break="random",
            local_search=local_search, enable_trimming=False,
        )
    assert search.call_count == (3 if local_search else 0)
    assert chain.call_count == 4
    assert all(rows.numel() == 0 for rows, _ in result[6])


@pytest.mark.parametrize("enable_trimming", [False, True])
@pytest.mark.parametrize("is_submodular", [False, True])
@pytest.mark.parametrize("L", [10., "L_bound"])
def test_pgm_trimming_initialization_updates_and_flops(is_submodular, L, enable_trimming):
    should_trim = is_submodular and enable_trimming
    # Submodular negative pair interaction: element 0 must be included,
    # element 1 excluded, and element 2 has singleton +1 but final marginal -1.
    def objective(x):
        x = x.to(torch.float64)
        return -x[:, 0] + 4 * x[:, 1] + x[:, 2] - 2 * x[:, 0] * x[:, 2], 7 * len(x)

    fn = SetFnReduction(objective, EneReductionMap(k=2, n=3, device=torch.device("cpu")))
    fn.is_submodular = is_submodular
    X_init = torch.tensor([[0.2], [0.8], [0.4]], dtype=torch.float64)
    iterates = []
    original_subgradient = fn.subgradient_lovasz_extension

    def record_iterate(X, tie_breaker):
        iterates.append(X.clone())
        return original_subgradient(X, tie_breaker)

    with patch.object(fn, "subgradient_lovasz_extension", side_effect=record_iterate), \
         patch.object(fn, "get_singleton_removal_marginals", wraps=fn.get_singleton_removal_marginals) as complements:
        result = pgm_lovasz_set(
            fn, X_init, num_steps=3, L=L, enable_trimming=enable_trimming
        )

    assert complements.call_count == int(should_trim) + int(L == "L_bound")
    torch.testing.assert_close(X_init, torch.tensor([[0.2], [0.8], [0.4]], dtype=torch.float64))
    setup_flops = 49 if should_trim or L == "L_bound" else 0
    assert result[8] == [21 + setup_flops, 21, 21, 21]
    if should_trim:
        torch.testing.assert_close(iterates[0], torch.tensor([[1.], [0.], [0.4]], dtype=torch.float64))
        assert all(X[0, 0] == 1 and X[1, 0] == 0 for X in iterates)
    else:
        torch.testing.assert_close(iterates[0], X_init)
    repeated = pgm_lovasz_set(
        fn, X_init, num_steps=3, L=L, enable_trimming=enable_trimming
    )
    assert repeated[8] == [21, 21, 21, 21]
    assert repeated[2] == result[2]
    assert repeated[4] == pytest.approx(result[4])


@pytest.mark.parametrize("reject_all", [False, True])
@pytest.mark.parametrize("is_submodular", [False, True])
def test_general_pgm_projection_gap_and_filtered_history(reject_all, is_submodular):
    fn = ModularSetFn(torch.tensor([[2., -1.]], dtype=torch.float64))
    if not is_submodular:
        fn.is_submodular = False
    X = torch.tensor([[0.9, 0.1]], dtype=torch.float64)
    num_steps = 5
    result = pgm_lovasz_set(
        fn, X, num_steps=num_steps, L=1., gap_tol=0.,
        filter_prefixes=(lambda _: []) if reject_all else None,
    )
    best, continuous, values, filtered, continuous_values, gaps, sets, times, flops, auxiliary, auxiliary_history = result
    torch.testing.assert_close(best, (torch.tensor([0]), torch.tensor([1])))
    torch.testing.assert_close(continuous, torch.tensor([[0., 1.]], dtype=torch.float64))
    if is_submodular:
        # Trimming reaches the optimum at initialization and the zero gap stops PGM.
        assert values == continuous_values == [-1.]
        assert gaps == [0.]
    else:
        # Without known submodularity, PGM records the zero gap and continues.
        assert values == [0.] + [-1.] * num_steps
        assert continuous_values == pytest.approx([1.7] + [-1.] * num_steps)
        assert gaps == [1.] + [0.] * num_steps
    steps = len(values)
    assert filtered == ([float("inf")] * steps if reject_all else values)
    assert len(times) == steps and flops == [0] * steps
    assert auxiliary is None and auxiliary_history == [None] * steps
    if reject_all:
        assert sets == [None] * steps
    else:
        if not is_submodular:
            assert sets[0][0].numel() == sets[0][1].numel() == 0
        torch.testing.assert_close(sets[-1], best)
        assert sets[-1][1].data_ptr() != best[1].data_ptr()
    torch.testing.assert_close(X, torch.tensor([[0.9, 0.1]], dtype=torch.float64))


@pytest.mark.parametrize("L", [3., "L_bound", "normalize", "polyak"])
@pytest.mark.parametrize("gap_tol", [None, 1e-6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reduction_set_histories_align_with_stacked_lattice_points(L, gap_tol, dtype):
    reduction_map = EneReductionMap(k=4, n=2, device=torch.device("cpu"))
    fn = SetFnReduction(
        lambda x: (x[:, 0].to(dtype) - x[:, 1].to(dtype).square(), 7 * len(x)), reduction_map, dtype=dtype
    )
    X = torch.full((fn.n, fn.b), 0.5)
    iterates = []
    original_subgradient = fn.subgradient_lovasz_extension

    def record_precision(X, tie_breaker):
        iterates.append(X.clone())
        subgradient_result = original_subgradient(X, tie_breaker)
        assert subgradient_result[0].dtype == dtype
        assert subgradient_result[2].dtype == dtype
        return subgradient_result

    settings = dict(
        num_steps=3, L=L, gap_tol=gap_tol, tie_break="random",
        filter_prefixes=make_lattice_prefix_filter(lambda chain: list(range(0, len(chain), 2)), True),
    )
    torch.manual_seed(12)
    with patch.object(fn, "subgradient_lovasz_extension", side_effect=record_precision):
        result = pgm_lovasz_set(fn, X, **settings)
    assert all(iterate.dtype == dtype for iterate in iterates[1:])
    best, _, values, filtered_values, _, _, sets, times, flops, best_point, points = result
    assert points.shape == (len(values), fn.n) and points.dtype == torch.long
    assert len(times) == len(values)
    chain_flops = 7 * fn.n * fn.b
    bound_flops = 7 * (2 * fn.n * fn.b + 1) if L == "L_bound" else 0
    assert flops == [chain_flops + bound_flops] + [chain_flops] * (len(values) - 1)
    assert fn.eval_single(best)[0].item() == min(values)
    torch.testing.assert_close(reduction_map.set2ints([best])[0], best_point)
    for selected, point, value in zip(sets, points, filtered_values):
        torch.testing.assert_close(reduction_map.set2ints([selected])[0], point)
        assert fn.eval_single(selected)[0].item() == value


def test_iteration_zero_preserves_actual_set_and_copies_cached_point():
    reduction_map = EneReductionMap(k=3, n=1, device=torch.device("cpu"))
    calls = []

    def lattice_value(x):
        calls.append(x)
        return -2. * x[:, 0].double(), 7 * len(x)

    fn = LinearCombinationSetFn(
        [SetFnReduction(lattice_value, reduction_map), ModularSetFn(torch.tensor([[1., 3.]]))],
        [1., 1.],
    )
    result = pgm_lovasz_set(fn, torch.tensor([[1, 0]]), num_steps=0, L=1.)
    best, _, values, _, _, gaps, sets, _, flops, point, points = result
    torch.testing.assert_close(best, (torch.tensor([0]), torch.tensor([0])))
    assert values == [-1.] and gaps == [0.] and flops == [14]
    torch.testing.assert_close(point, torch.tensor([1]))
    torch.testing.assert_close(sets[0], best)
    torch.testing.assert_close(points[0], point)
    assert len(calls) == 1
    for retained in (*best, *sets[0], point, points[0]):
        assert retained.untyped_storage().nbytes() == retained.numel() * retained.element_size()
    # The other singleton maps to the same point but has a different value.
    assert fn.eval_single((torch.tensor([0]), torch.tensor([1])))[0].item() == 1.


def test_reduction_accepts_initialization_converted_by_caller():
    reduction_map = EneReductionMap(k=3, n=2, device=torch.device("cpu"))
    fn = SetFnReduction(lambda x: (-x.double().sum(dim=1), 7 * len(x)), reduction_map)
    X = reduction_map.ints2binary(torch.tensor([[1, 2]]))[0].long()
    with patch.object(reduction_map, "ints2binary", side_effect=AssertionError("unexpected inverse mapping")):
        result = pgm_lovasz_set(fn, X, num_steps=0, L=1.)
    assert len(result) == 11
    torch.testing.assert_close(result[1], X)
    torch.testing.assert_close(result[9], torch.tensor([2, 2]))
    assert result[2] == [-4.] and result[4] == [-3.] and result[8] == [28]
    assert result[10].shape == (1, 2) and result[10].dtype == torch.long


@pytest.mark.parametrize("prefixes", [None, [0], [1], []])
def test_pgm_preserves_mixed_set_values_and_cached_points(prefixes):
    reduction_map = EneReductionMap(k=3, n=1, device=torch.device("cpu"))
    # Choose the singleton that R would not recover from the shared lattice point.
    X = 1 - reduction_map.ints2binary(torch.tensor([[1]]))[0].long()
    weights = torch.where(X.bool(), 1., 3.)
    calls = []

    def lattice_value(x):
        calls.append(x)
        return -2. * x[:, 0].double(), 7 * len(x)

    fn = LinearCombinationSetFn(
        [SetFnReduction(lattice_value, reduction_map), ModularSetFn(weights)], [1., 1.],
    )
    with patch.object(reduction_map, "ints2binary", side_effect=AssertionError("unexpected inverse mapping")), \
         patch.object(reduction_map, "set2ints", side_effect=AssertionError("unexpected remapping")):
        result = pgm_lovasz_set(
            fn, X, num_steps=0, L=1.,
            filter_prefixes=None if prefixes is None else lambda _: prefixes,
        )
    assert len(calls) == 1 and len(result) == 11
    torch.testing.assert_close(result[0], X.nonzero(as_tuple=True))
    torch.testing.assert_close(result[9], torch.tensor([1]))
    torch.testing.assert_close(result[1], X)
    assert result[2] == [-1.] and result[4] == [-1.] and result[8] == [14]
    assert result[10].shape == (1, 1) and result[10].dtype == torch.long
    if prefixes == []:
        assert result[3] == [float("inf")]
        assert result[6] == [None]
    else:
        assert result[3] == ([0.] if prefixes == [0] else [-1.])
        torch.testing.assert_close(result[10], torch.tensor([[0 if prefixes == [0] else 1]]))


def test_reduction_accepts_one_element_continuous_warm_start():
    reduction_map = EneReductionMap(k=2, n=1, device=torch.device("cpu"))
    fn = SetFnReduction(lambda x: (-x[:, 0].double(), 0), reduction_map)
    X = torch.tensor([[0.25]], dtype=torch.float64)
    with patch.object(reduction_map, "ints2binary", side_effect=AssertionError("unexpected inverse mapping")):
        result = pgm_lovasz_set(fn, X, num_steps=0, L=1.)
    torch.testing.assert_close(result[1], X)
    assert result[4] == [-0.25]


@pytest.mark.parametrize("reset_step_size", [True, False])
def test_dca_step_size_counts_actual_updates_after_early_stopping(reset_step_size):
    mapping = EneReductionMap(k=2, n=4, device=torch.device("cpu"))

    def objective(x):
        return ((x[:, 0] - x[:, 1]).abs() + x[:, 2] - x[:, 3]).double(), 0

    F = SetFnReduction(objective, mapping)
    F.is_submodular = True
    H = ModularSetFn(torch.zeros(4, 1))
    result = dca_dsm(
        F, F, H, torch.tensor([1, 0, 1, 0]), num_outer_steps=2, num_inner_steps=5,
        inner_solver="pgm", L="normalize", inner_gap_tol=0., reset_step_size=reset_step_size,
    )
    # Both solves close the gap after one update. The second starts at (0, 1, 0, 1)
    # and moves to (eta, 1 - eta, 0, 1), with a fresh dual average.
    inner_values, inner_gaps = result[8:10]
    assert inner_gaps == [[], [2., 0.], [1., 0.]]
    eta = 1. if reset_step_size else 1 / sqrt(2)
    assert inner_values[2] == pytest.approx([0., abs(2 * eta - 1) - 1])


def test_dca_zero_marginal_does_not_restart():
    # Removing the first coordinate leaves F unchanged at -0.2.
    Q = torch.tensor([[0.2, -0.1, 0.], [-0.1, -0.2, 0.], [0., 0., -0.2]], dtype=torch.float64)
    mapping = EneReductionMap(k=2, n=3, device=torch.device("cpu"))
    F = SetFnReduction(QuadraticLatticeFn(Q, k=2), mapping)
    F.is_submodular = True
    H = ModularSetFn(torch.zeros(3, 1))
    result = dca_dsm(
        F, F, H, torch.ones(3, dtype=torch.long), num_outer_steps=3, num_inner_steps=0,
        inner_solver="pgm", L="normalize",
    )
    assert result[0] == [-0.2, -0.2]


def test_dca_restarts_from_unrestricted_neighbor_outside_set_neighborhood():
    # R(2) uses both unit weights. Its one-element neighbors map to 1 or 4,
    # while the unrestricted +1 move reaches the optimum at 3.
    mapping = EneReductionMap(k=5, n=1, device=torch.device("cpu"))
    table = torch.tensor([0., -2., -4., -5., 0.], dtype=torch.float64)
    F = SetFnReduction(lambda x: (table[x[:, 0]], 7 * len(x)), mapping)
    H = SetFnReduction(lambda x: (-3. * x[:, 0].double().square(), 0), mapping)
    G = LinearCombinationSetFn([F, H], [1., 1.], is_submodular=True)
    S = mapping.ints2set(torch.tensor([[2]]))[0]
    best_set_neighbor, _, _ = F.get_best_neighbors(S)
    assert best_set_neighbor[0] == -2.
    result = dca_dsm(
        F, G, H, torch.tensor([2]), num_outer_steps=2, num_inner_steps=0,
        inner_solver="pgm", L="normalize",
    )
    assert result[0] == result[1] == result[2] == [-4., -5., -5.]
    torch.testing.assert_close(result[3], torch.tensor([[2], [3], [3]]))
    assert result[5][1] == 7 * (3 + 4)  # Outer chain plus all four feasible lattice moves.


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("reject_all", [False, True])
@pytest.mark.parametrize("L", ["L_bound", "normalize", "polyak"])
@pytest.mark.parametrize("g_is_submodular", [False, True])
def test_dca_uses_auxiliary_points_for_filtered_lattice_history(batched, reject_all, L, g_is_submodular):
    reduction_map = EneReductionMap(k=3, n=1, device=torch.device("cpu"))
    G = SetFnReduction(lambda x: (-3. * x[:, 0].double().square(), 0), reduction_map)
    G.is_submodular = g_is_submodular
    H = SetFnReduction(lambda x: (-x[:, 0].double().square(), 0), reduction_map)
    F = SetFnReduction(lambda x: (-2. * x[:, 0].double().square(), 0), reduction_map)
    num_inner_steps = 2
    result = dca_dsm(
        F, G, H, torch.tensor([[1]]) if batched else torch.tensor([1]),
        num_outer_steps=2, num_inner_steps=num_inner_steps, inner_solver="pgm", L=L,
        filter_fn=(lambda chain: []) if reject_all else lambda chain: (chain[:, 0] == 1).nonzero().flatten().tolist(),
        filter_zero=True,
    )
    values, filtered_values, continuous_values, points = result[:4]
    assert values == [-8., -8.] and continuous_values == [-2., -2.]
    assert points.shape == (2, 1) and points.dtype == torch.long
    # The inner problem inherits G's submodularity flag and starts with zero gap.
    inner_values, inner_filtered, _, inner_gaps = result[6:10]
    inner_count = 1 if g_is_submodular else num_inner_steps + 1
    assert inner_gaps == [[], [0.] * inner_count]
    assert inner_values == [[], [-8.] * inner_count]
    if reject_all:
        assert filtered_values == [float("inf"), float("inf")]
        assert inner_filtered == [[], [float("inf")] * inner_count]
    else:
        assert filtered_values == [-2., -2.]
        assert inner_filtered == [[], [-2.] * inner_count]
        torch.testing.assert_close(points, torch.tensor([[1], [1]]))
