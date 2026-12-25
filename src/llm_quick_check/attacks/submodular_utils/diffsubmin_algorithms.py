"""
Difference of submodular minimization algorithms
"""
import torch
from typing import Literal
from collections.abc import Callable
from copy import deepcopy
from torch import Tensor
from math import inf, sqrt, isclose
from tqdm import trange
import sys
import logging
import time

from .setfn_reductions import SetFnReduction
from .set_fn_instances import ModularSetFn
from .set_functions import LinearCombinationSetFn, SetFunction


_tol = 1e-6


def make_lattice_filter(
    filter_fn: Callable[[Tensor], list[int]] | None = None, filter_zero: bool = False
) -> Callable[[Tensor], list[int]] | None:
    """Build a filter_lattice callback with precomputed zero point eligibility.

    Accept a single point of shape (n,) or a batch of shape (batch_size, n).
    Treat a single point as a one-row batch, returning [0] if retained or [].
    The underlying filter_fn always receives a batch.
    
    Apply filter_fn only to nonzero lattice points and map its retained indices
    back to the input batch. Zero points are retained when filter_zero is False, 
    without calling filter_fn on them. Return indices in ascending order. 
    Return None when filter_fn is None; filter_zero requires a filter_fn.
    """
    if filter_fn is None:
        assert not filter_zero, "filter_zero requires filter_fn"
        return None

    def filter_lattice(x: Tensor) -> list[int]:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        nonzero_rows_mask = x.any(dim=1)
        nonzero_row_indices = nonzero_rows_mask.nonzero().flatten()
        retained = nonzero_row_indices.tolist()
        if retained:
            retained = [retained[i] for i in filter_fn(x[nonzero_row_indices])]
        if not filter_zero:
            retained += (~nonzero_rows_mask).nonzero().flatten().tolist()
        return sorted(retained)

    return filter_lattice


def make_lattice_prefix_filter(
    filter_fn: Callable[[Tensor], list[int]] | None = None, filter_zero: bool = False
) -> Callable[[Tensor], list[int]] | None:
    """Build a filter_prefixes callback using the cached lattice chain.

    filter_fn returns retained nonempty chain-row indices. 
    Return a list of ascending prefix indices, shifted by one, with zero 
    prepended if filter_zero is False. 
    Return None when filter_fn is None; filter_zero requires a filter_fn.
    """
    if filter_fn is None:
        assert not filter_zero, "filter_zero requires filter_fn"
        return None

    def filter_prefixes(x_chain: Tensor) -> list[int]:
        retain_idx = filter_fn(x_chain)
        return ([] if filter_zero else [0]) + [i + 1 for i in sorted(retain_idx)]

    return filter_prefixes


def trim_ground_set(F_set: SetFunction, X_init: Tensor) -> tuple[Tensor, int]:
    """Trim ground set for a normalized submodular set function by setting 
    entries in X_init to 1 or 0.

    Set X_init[u] = 1 if F(u) < 0 (u included in solution) and X_init[u] = 0
    if F(u | U \ {u}) > 0 for u = (i, j) (u excluded from solution)
    Submodularity guarantees these coordinates remain fixed under PGM updates.
    Return modified X_init and the total evaluation flop count.
    """
    # TODO: we can use tighter Lipschitz and domain diameter bounds after trimming
    # in PGM; see "trimming_bounds.md" in notes.
    singleton_vals, flops_singletons = F_set.get_singleton_vals()
    singleton_rmv_vals, flops_singletons_rmv = F_set.get_singleton_removal_marginals()
    include_mask = singleton_vals < 0
    exclude_mask = singleton_rmv_vals > 0
    X_init[include_mask] = 1
    X_init[exclude_mask] = 0
    num_trimmed = (include_mask | exclude_mask).sum().item()
    logging.info(
        "Trimmed %d of %d ground-set elements (%.2f%%).",
        num_trimmed, X_init.numel(), 100 * num_trimmed / X_init.numel(),
    )
    return X_init, flops_singletons + flops_singletons_rmv


def _local_search_point(
    X: Tensor,
    order: tuple[Tensor, Tensor],
    S: tuple[Tensor, Tensor],
    S_neighbor: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor, int]:
    """Adjust the changed coordinate and keep both sets as prefixes of the greedy order."""
    m = S[0].numel()
    changed = torch.zeros_like(X, dtype=torch.bool)
    changed[S] = True
    changed[S_neighbor] ^= True # XOR

    X_tilde = X.clone()
    old_pos = changed[order].nonzero().item()
    if S_neighbor[0].numel() > m: # elt added
        X_tilde[changed] = X[order][m - 1] if m else 1
        new_pos = m
        action = "added"
    else: # elt removed
        X_tilde[changed] = X[order][m] if m < X.numel() else 0
        new_pos = m - 1
        action = "removed"

    # Keep the original order except for the moved element. Place the moved element
    # between the last member of S and the first nonmember
    N = X.numel()
    tie_breaker_tilde = torch.empty_like(X, dtype=torch.float64)
    tie_breaker_tilde[order] = torch.arange(N, 0, -1, device=X.device, dtype=tie_breaker_tilde.dtype)
    tie_breaker_tilde[changed] = N - m + 0.5
    shift = new_pos - old_pos
    num_prefixes_changed = max(abs(shift) - 1, 0)
    logging.info(
        "Local search moved %s element in ordering from position %d to %d (shift %+d, out of %d).",
        action, old_pos, new_pos, shift, N,
    )
    return X_tilde, tie_breaker_tilde, num_prefixes_changed


# TODO: Both PGM and DCA essentially ignore filtering for the opt itself for now, except for storing filtered solutions at each iteration.
# This would change if we modify GCG loss to return larger values for unreachable solutions.

# TODO: might be good to actually define a PGM class with step method to have standardized interface for different optimization methods
# for now let's implement it as a standalone function similar to Matlab code
# Note that this is will be mostly used for non-submodular functions. In DCA, we will use MNP as inner solver.
def pgm_lovasz_set(
    F_set: SetFunction,
    X_init: Tensor,
    num_steps: int,
    L: float | Literal["L_bound", "normalize", "polyak"],
    tie_break: Literal["random"] | Tensor | None = None,
    gap_tol: float | None = None,
    enable_trimming: bool = True,
    step_offset: int = 0,
    local_search: bool = False,
    F_opt_estimate: float | None = None,
    filter_prefixes: Callable[[object | None], list[int]] | None = None,
    filter_neighbors: Callable[[object | None], list[int]] | None = None,
):
    """Apply projected subgradient method (PGM) to the problem min_{X in [0,1]^n x b} f_L(X)
    where f_L is the Lovasz extension of a normalized set function F_set: 2^([n] x [b]) -> R.

    At each iteration, X is updated as X = proj_[0,1]^{n x b}(X - eta * s) with s a subgradient of f_L at X
    obtained by Edmonds' greedy algorithm, then rounded to a set S in [n] x [b]
    satisfying F_set(S) <= f_L(X).

    Args:
        F_set: SetFunction instance.
        X_init: Initial solution in [0,1]^(n x b), Tensor of shape (n, b).
        num_steps: Maximum number of optimization steps.
        L: Positive float or one of "L_bound", "normalize", "polyak". Determines the step size eta.
        If a float, it is used as the Lipschitz constant of f_L, with eta = D / (L sqrt(step_offset + t + 1)) and D = sqrt(n b).
        If 'L_bound', compute L with F_set.lovasz_L_bound().
        If 'normalize', normalize the subgradient (L = ||s||).
        If 'polyak', use eta = (f_L(X^t) - target) / ||s||^2. The target defaults to the
        best dual value so far, which may exceed the objective for non-submodular functions.
        tie_break: Determines how ties in the sorting used by Edmonds' greedy algorithm are broken.
        If "random", a new random permutation is drawn at each iteration. If a Tensor of shape (n, b),
        it is used as a fixed tie-breaking order at every iteration. If None, ties are broken by the original order.
        gap_tol: When F_set.is_submodular, stop when duality gap is less than gap_tol. 
        Use only if F_set is submodular, otherwise duality gap is not guaranteed to converge.
        enable_trimming: Trim the ground set before optimization when F_set.is_submodular
        is True. Defaults to True; ignored for functions not known to be submodular.
        step_offset: Number of previous updates to count in the step-size schedule.
        Dual averaging starts fresh on each call. Polyak steps ignore this offset.
        local_search: After each PGM update, check if any neighbors of the rounded set
        lowers the objective by more than _tol, then compute the subgradient at an adjusted 
        point X_tilde^t where both sets are prefixes. 
        F_opt_estimate: Fixed estimate of the minimum of f_L to use as the target
        when L='polyak'. An estimate above the current objective gives a negative step.
        Other step-size rules ignore this argument.
        filter_prefixes: Optional callback taking the chain's auxiliary data and returning
        eligible prefix indices for filtered rounding.
        filter_neighbors: Optional callback taking neighbor auxiliary data and returning
        eligible zero-based neighbor indices. When local_search=True, provide both
        filter_prefixes and filter_neighbors or neither.
        Filtering only affects the reported solutions.

    Returns:
        best_discrete_sol: Tuple (rows, cols) of long tensors, the unfiltered set with the lowest
        objective value over all iterations. None if no iteration was run.
        best_continuous_sol: Tensor of shape (n, b), the fractional point that produced best_discrete_sol.
        discrete_obj_values: List of T floats, discrete objective values F_set(S^t) for each iteration t.
        With local search, record the minimum over the evaluated prefixes of X^t and X_tilde^t.
        T is number of iterations ran (includes initial iter, can be less than num_steps + 1 if converged earlier).
        discrete_obj_values_filtered: Minimum over eligible prefixes, including those of X_tilde^t and the best
        eligible neighbor when local search improves the unfiltered objective.
        Entries are inf when no eligible candidate is considered.
        continuous_obj_values: List of T floats, continuous objective values f_L(X^t) for each iteration t.
        With local search, evaluate f_L(X_tilde^t) at every iteration, including the last.
        duality_gaps: List of T floats, gap between the best discrete objective so far and the dual value of the
        averaged subgradient. True duality gaps only if F_set is submodular.
        discrete_sols_filtered: List of T sets as (rows, cols) tuples, filtered if filtering is enabled.
        Entries are None when no candidate solution was retained by the filter.
        times: List of T floats, wall clock time of each iteration (the update step is counted in the next iteration).
        flops: List of T ints, flops for each iteration.
        best_auxiliary_sol: Optional auxiliary output for best_discrete_sol.
        auxiliary_sols_filtered: Optional auxiliary outputs for discrete_sols_filtered, stacked along
        dimension 0 if all entries are tensors, otherwise a list of length T.
        This is a tensor of shape (T, n) containing cached lattice points x^t in V^n for SetFnReduction,
        or a list of None for functions without auxiliary output. Ignore entries with infinite filtered values.
    """
    # TODO: add option to only store solutions that improve best objective.
    # Keeping old doc string to reuse in this case:
    # discrete_obj_values: List of best discrete objective values min_{i <= t} F(x^i) for each iteration t.
    # continuous_obj_values: List of continuous objective values f_L(X^i*(b)) corresponding to best discrete solution
    # x^i*(b) = argmin_{i <= t} F(x^i) for each iteration t.
    # discrete_sols: List of best discrete solution x^i*(b) for each iteration b.

    logging.info(f"Running PGM for {num_steps} iterations, L set to {L}, and gap tolerance to {gap_tol}")
    time_start = time.time() # include initialization time in iter 0 time

    # Initialize X in [0,1]^(n x b)
    assert X_init.shape == (F_set.n, F_set.b), "X_init must have shape (n, b)"
    assert X_init.device == F_set.device, "X_init and F_set must use the same device"
    assert ((X_init >= 0) & (X_init <= 1)).all(), "X_init must have entries in [0, 1]"
    if local_search:
        assert (filter_prefixes is None) == (filter_neighbors is None), (
            "Provide both filters or neither when local_search=True."
        )
    X = X_init
    flops_trimming = 0
    if enable_trimming and F_set.is_submodular:
        X, flops_trimming = trim_ground_set(F_set, X_init.clone())

    n, b = X.shape
    D = sqrt(n*b) # domain diameter
    # if gap_tol is not None:
    dual_avg = torch.zeros_like(X)

    flops_L = 0
    normalize = False
    polyak = False
    if isinstance(L, str):
        if L == "L_bound":
            L, flops_L = F_set.lovasz_L_bound()
            logging.info("Lipschitz constant computed by lovasz_L_bound: %s", L)
            L = max(L, 1e-12) # L < 1e-12 shouldn't happen unless F = 0 but just in case
        elif L == "normalize":
            normalize = True
        elif L == "polyak":
            if F_opt_estimate is None and not F_set.is_submodular:
                logging.warning(
                    "F_set is not known to be submodular. Polyak step sizes may be negative "
                    "because the dual value may exceed the current objective."
                )
            polyak = True
            polyak_target = -inf if F_opt_estimate is None else F_opt_estimate
        else:
            raise ValueError("If L is a string, it must be 'L_bound' or 'normalize' or 'polyak'.")
    else:
        assert L > 0, "Lipschitz constant L must be positive"

    if isinstance(tie_break, Tensor):
        assert tie_break.shape == (n, b), "Tie break tensor must be of shape (n, b)"
        tie_break = tie_break.to(device=X.device)

    discrete_obj_values = [0.0 for _ in range(num_steps+1)]
    discrete_obj_values_filtered = [0.0 for _ in range(num_steps+1)]
    continuous_obj_values = [0.0 for _ in range(num_steps+1)]
    duality_gaps = [0.0 for _ in range(num_steps+1)] # if gap_tol is not None else None
    discrete_sols_filtered = [] # needed when used as standalone solver
    auxiliary_sols_filtered = []
    best_auxiliary_sol = None
    times = [0.0 for _ in range(num_steps+1)]
    flops = [0 for _ in range(num_steps+1)]
    best_discrete_obj = inf
    best_continuous_sol = None # needed when used as inner solver for DCA
    best_discrete_sol = None # needed when used as inner solver for DCA
    # best_continuous_obj = inf
    n_ls_improvements = 0 # TODO: add a budget input based on total flops or of reg pgm steps and stop when we reach budget
    n_ls_prefixes_changed = 0

    for iter in (pbar := trange(num_steps+1, file=sys.stdout)):
        if isinstance(tie_break, Tensor):
            tie_breaker = tie_break
        elif tie_break == "random":
            tie_breaker = torch.randperm(n * b, device=X.device, dtype=torch.long).view(n, b)
        else:
            tie_breaker = None
        subgradient, order, Fvalues, flops_iter, auxiliary_data = F_set.subgradient_lovasz_extension(X, tie_breaker)
        round_unfiltered, round_filtered = F_set.round_lovasz_extension(
            order=order, Fvalues=Fvalues, auxiliary_input=auxiliary_data,
            filter_prefixes=filter_prefixes,
        )  # (F_round, S_round, auxiliary_round), (F_round_filtered, S_round_filtered, auxiliary_round_filtered)

        X_tilde = X
        if local_search and iter > 0:
            best_neighbor, best_neighbor_filtered, flops_neighbors = F_set.get_best_neighbors(
                round_unfiltered[1], filter_neighbors=filter_neighbors, F_S=round_unfiltered[0],
            )
            flops_iter += flops_neighbors
            if best_neighbor[0] < round_unfiltered[0] - _tol:
                n_ls_improvements += 1
                logging.info(
                    "Local search found a better neighbor at PGM iteration %d. Objective decreased from %s to %s.",
                    iter, round_unfiltered[0], best_neighbor[0],
                )
                X_tilde, tie_breaker_tilde, num_prefixes_changed = _local_search_point(
                    X, order, round_unfiltered[1], best_neighbor[1]
                )
                n_ls_prefixes_changed += num_prefixes_changed
                # TODO: we can reuse some of the chain evaluations from X since only some changed
                subgradient, order, Fvalues, flops_ls_subgrad, auxiliary_data = F_set.subgradient_lovasz_extension(
                    X_tilde, tie_breaker_tilde
                )
                flops_iter += flops_ls_subgrad
                # Rounding X_tilde^t reuses the chain values and satisfies
                # F(Round(X_tilde^t)) <= F(best_neighbor) < F(Round(X^t))
                # since best_neighbor is a prefix of X_tilde.
                round_unfiltered, round_tilde_filtered = F_set.round_lovasz_extension(
                    order=order, Fvalues=Fvalues, auxiliary_input=auxiliary_data,
                    filter_prefixes=filter_prefixes,
                )
                # Explicitly select unfiltered prefix if eligible to avoid 
                # selecting neighbor due to numerical error
                if round_tilde_filtered[0] == round_unfiltered[0]:
                    round_filtered = round_tilde_filtered
                else:
                    round_filtered = min(round_tilde_filtered, round_filtered, best_neighbor_filtered, key=lambda result: result[0])
        
        cont_value = F_set.lovasz_extension(X_tilde, subgradient, Fvalues)
        F_round, S_round, auxiliary_round = round_unfiltered
        F_round_filtered, S_round_filtered, auxiliary_round_filtered = round_filtered
        if F_round < best_discrete_obj:
            best_discrete_obj = F_round
            best_discrete_sol = (S_round[0].clone(), S_round[1].clone())
            best_auxiliary_sol = auxiliary_round.clone() if isinstance(auxiliary_round, Tensor) else deepcopy(auxiliary_round)
            best_continuous_sol = X_tilde.clone()
            # best_continuous_obj = cont_value

        discrete_obj_values[iter] = F_round # best_discrete_obj
        discrete_obj_values_filtered[iter] = F_round_filtered
        continuous_obj_values[iter] = cont_value # best_continuous_obj
        discrete_sols_filtered.append(
            None if S_round_filtered is None else (S_round_filtered[0].clone(), S_round_filtered[1].clone())
        )
        auxiliary_sols_filtered.append(
            auxiliary_round_filtered.clone() if isinstance(auxiliary_round_filtered, Tensor) else deepcopy(auxiliary_round_filtered)
        )

        # if gap_tol is not None: # not used if gap_tol is None but we can still compute it since it's relatively cheap
        dual_avg = (dual_avg * iter + subgradient) / (iter + 1)
        # see Bach_learning_new Section 10.8 Proposition 10.4  #TODO: add proper reference here
        dual_value = torch.clamp(dual_avg, max=0).sum().item()
        duality_gap = best_discrete_obj - dual_value
        duality_gaps[iter] = duality_gap

        # PGM update is included in next iteration time
        times[iter] = time.time() - time_start

         # TODO: add flops for prefill to initial step flops as done in GCG if we do prefill
        flops[iter] = flops_iter
        if iter == 0:
            flops[iter] += flops_L + flops_trimming

        pbar.set_postfix({"Discrete obj value": discrete_obj_values[iter], "Discrete obj value filtered": discrete_obj_values_filtered[iter], "Continuous obj value": continuous_obj_values[iter], "Best discrete obj value": best_discrete_obj, "Duality gap": duality_gaps[iter]})
        if F_set.is_submodular and gap_tol is not None and duality_gaps[iter] <= gap_tol:
            logging.info(f"Duality gap {duality_gap:.4f} <= tolerance {gap_tol:.4f} reached after {iter} iterations, stopping.")
            break

        time_start = time.time()
        if iter < num_steps: # no update in last iteration
            step_number = step_offset + iter + 1
            if polyak or normalize:
                subgradient_norm = subgradient.norm().item()
                if subgradient_norm < 1e-12:
                    logging.info(f"Subgradient norm {subgradient_norm:.4f} < 1e-12.")
                    #TODO: if F is submodular we should stop. Otherwise still stop?
                    if gap_tol is not None:
                        break
                if polyak:
                    if F_opt_estimate is None:
                        polyak_target = max(polyak_target, dual_value)
                    eta = (cont_value - polyak_target) / max(subgradient_norm, 1e-12)**2
                else:
                    eta = D / (max(subgradient_norm, 1e-12) * sqrt(step_number))
            else:
                eta = D / (L * sqrt(step_number))

            X = X - eta * subgradient
            X = torch.clamp(X, min=0, max=1)

    if local_search:
        logging.info(
            "Local search improved over the rounded solution in %d of %d PGM iterations (%d total prefixes changed with X_tilde).",
            n_ls_improvements, iter, n_ls_prefixes_changed,
        )

    continuous_obj_values = continuous_obj_values[:iter+1]
    discrete_obj_values = discrete_obj_values[:iter+1]
    discrete_obj_values_filtered = discrete_obj_values_filtered[:iter+1]
    duality_gaps = duality_gaps[:iter+1]
    times = times[:iter+1]
    flops = flops[:iter+1]
    if all(isinstance(auxiliary, Tensor) for auxiliary in auxiliary_sols_filtered):
        auxiliary_sols_filtered = torch.stack(auxiliary_sols_filtered)

    return best_discrete_sol, best_continuous_sol, discrete_obj_values, discrete_obj_values_filtered, continuous_obj_values, duality_gaps, discrete_sols_filtered, times, flops, best_auxiliary_sol, auxiliary_sols_filtered


# TODO: add a generic version of DCA that accepts general set function 
def dca_dsm(
    F_set: SetFnReduction,
    G_set: SetFunction,
    H_set: SetFunction,
    x_init: Tensor,
    num_outer_steps: int,
    num_inner_steps: int,
    inner_solver: Literal["pgm", "mnp"],
    outer_tol: float = 1e-5,
    inner_gap_tol: float | None = 1e-5,
    tie_break: Literal["random"] | None = None,
    L: Literal["L_bound", "normalize", "polyak"] = "L_bound",
    reset_step_size: bool = True,
    filter_fn: Callable[[Tensor], list[int]] | None = None,
    filter_zero: bool = False,
):
    """
    Implement the difference of convex algorithm (DCA) variant from El Halabi et al. 2023 (Algorithm 2)
    for the difference of submodular minimization (DSM) problem min_{S} F_set(S):= G_set(S) - H_set(S), which
    applies DCA to the equivalent continuous problem min_{X in [0,1]^n x b} f_L(X) := g_L(X) - h_L(X).
    Here F_set, G_set, H_set: 2^([n] x [b]) -> R are set functions, and f_L, g_L, h_L are their
    Lovasz extensions. F_set is a reduction of a lattice function F: V^n -> R; G_set and H_set
    need not be lattice reductions.

    @InProceedings{elhalabi2023dsm,
      title={Difference of Submodular Minimization via DC Programming},
      author={Marwa El Halabi and George Orfanides and Tim Hoheisel},
      booktitle = {Proceedings of the 40th International Conference on Machine Learning},
      year={2023},
    }

    At each outer step, h_L is linearized at the current iterate X using a subgradient s of h_L, and the
    resulting convex upper bound f_upperbd(X) = g_L(X) - <s, X> on f_L is (approximately) minimized by the
    inner solver, warm started at X. At convergence, the algorithm restarts from the best neighbor of the
    current discrete solution only if it lowers the discrete objective by more than _tol.

    Args:
        F_set: SetFnReduction instance for F. 
        G_set: SetFunction instance for the submodular component G_set.
        H_set: SetFunction instance for the submodular component H_set.
        x_init: Initial solution in V^n. Tensor of type long and shape (n,) or (1, n).
        num_outer_steps: Maximum number of DCA (outer) iterations.
        num_inner_steps: Maximum number of iterations of the inner solver.
        inner_solver: "pgm" for pgm_lovasz_set, "mnp" (minimum norm point) is not implemented yet.
        outer_tol: Stop (or restart from the best neighbor) when f_L(X^t) - f_L(X^{t-1}) <= outer_tol.
        inner_gap_tol: Duality gap tolerance passed to the inner solver.
        tie_break: If "random", ties in the sorting used by Edmonds' greedy algorithm are broken by a random
        permutation drawn at each outer iteration. Otherwise ties are broken by the original order.
        L: Inner PGM step-size strategy: 'L_bound' uses F_set_upperbd.lovasz_L_bound(),
        'normalize' normalizes subgradients, and 'polyak' uses the Polyak step size.
        reset_step_size: Restart PGM's step-size schedule at each outer iteration.
        If False, count all PGM updates across all outer iterations.
        filter_fn: Optional callback returning retained lattice-point indices.
        filter_zero: Whether to exclude zero from filtered rounding and neighbor search.

    Returns:
        discrete_obj_values: List of T floats, discrete objective values F(x^t) for each outer step t, where x^t
        is obtained by rounding the iterate X^t. T is the number of outer steps ran + 1 for initialization result
        (can be less than num_outer_steps + 1 if DCA converged to a local min earlier).
        discrete_obj_values_filtered: same as discrete_obj_values but with filtered solutions if filtering is enabled.
        Entries are inf for outer steps where no candidate solution was retained by the filter.
        continuous_obj_values: List of T floats, continuous objective values f_L(X^t) for each outer step t.
        discrete_sols_filtered: Tensor of shape (T, n) and type long, discrete solutions x^t in V^n for each outer
        step t. If filtering is enabled, these are the filtered solutions.
        times: List of T floats, wall clock time of each outer step (including its inner steps).
        flops: List of T ints, flops of each outer step (including its inner steps).
        inner_discrete_values: List of T lists of floats, discrete objective values of the inner solver
        for each outer step. Note these are values of the upper bound F_upperbd, not of F.
        inner_discrete_values_filtered: same as inner_discrete_values but with filtered solutions if filtering is enabled.
        inner_continuous_values: List of T lists of floats, continuous objective values of the inner solver
        for each outer step.
        inner_duality_gaps: List of T lists of floats, duality gaps of the inner solver for each outer step.
        inner_times: List of T lists of floats, times of the inner iterations of each outer step.
        inner_flops: List of T lists of ints, flops of the inner iterations of each outer step.
        All inner_*[0] are empty (initialization result, inner solver not run).
    """
    # Decided to implement DCA-Restart version for now since simpler and faster.
    # TODO: add DCA-LS version from our ContDSMin paper later since it can perform better in practice
    # when a good initialization is not provided? 
    # We would need to restrict the local search then to true set neighbors for that variant
    logging.info(f"Running DCA for {num_outer_steps} outer iterations and {num_inner_steps} inner iterations")
    time_start = time.time()

    if x_init.dim() == 1:
        x_init = x_init.unsqueeze(0)
    # map x_init to X in [0,1]^n x b
    X = F_set.map.ints2binary(x_init)[0].to(dtype=torch.long)
    n, b = X.shape
    filter_prefixes = make_lattice_prefix_filter(filter_fn, filter_zero)
    filter_neighbors = make_lattice_filter(filter_fn, filter_zero)

    discrete_obj_values = [0.0 for _ in range(num_outer_steps + 1)]
    inner_discrete_values: list[list[float]] = [[] for _ in range(num_outer_steps + 1)]
    discrete_obj_values_filtered = [0.0 for _ in range(num_outer_steps + 1)]
    inner_discrete_values_filtered: list[list[float]] = [[] for _ in range(num_outer_steps + 1)]
    continuous_obj_values = [0.0 for _ in range(num_outer_steps + 1)]
    inner_continuous_values: list[list[float]] = [[] for _ in range(num_outer_steps + 1)]
    inner_duality_gaps: list[list[float]] = [[] for _ in range(num_outer_steps + 1)]
    inner_times: list[list[float]] = [[] for _ in range(num_outer_steps + 1)]
    inner_flops: list[list[int]] = [[] for _ in range(num_outer_steps + 1)]
    discrete_sols_filtered = torch.empty((num_outer_steps + 1, n), dtype=torch.long, device=X.device)
    times = [0.0 for _ in range(num_outer_steps + 1)]
    flops = [0 for _ in range(num_outer_steps + 1)]

    # no need to compute initial obj value, it will be computed in first inner iteration
    initialization_time = time.time() - time_start
    step_offset = 0

    for iter in trange(num_outer_steps, file=sys.stdout):
        result_idx = iter + 1
        tie_breaker = torch.randperm(n * b, device=X.device, dtype=torch.long).view(n, b) if tie_break == "random" else None
        subgrad_H, _, Hvalues, flops_subgrad_H, x_chain = H_set.subgradient_lovasz_extension(X, tie_breaker) # subgrad_H is (n, b)

        if inner_solver == "pgm":
            # minimize upper bound on F_set: F_set_upperbd(S) = G_set(S) - <subgrad_H, 1_S>
            H_set_lowerbd = ModularSetFn(subgrad_H, dtype=H_set.dtype)
            # if we add supermodular attribute, submodularity could be inferred here
            F_set_upperbd = LinearCombinationSetFn([G_set, H_set_lowerbd], [1.0, -1.0], is_submodular=G_set.is_submodular)

            # warm start pgm with current X as initial solution
            inner_best_set, inner_best_continuous_sol, inner_discrete_values[result_idx], inner_discrete_values_filtered[result_idx], \
            inner_continuous_values[result_idx], inner_duality_gaps[result_idx], inner_sets_filtered, inner_times[result_idx], inner_flops[result_idx], \
            _, inner_discrete_sols_filtered = \
                pgm_lovasz_set(
                    F_set_upperbd, X, num_inner_steps, L, tie_break=tie_breaker,
                    gap_tol=inner_gap_tol, enable_trimming=False, step_offset=step_offset,
                    filter_prefixes=filter_prefixes,
                )
            if not reset_step_size:
                # PGM results includes the initial evaluation before the first update.
                step_offset += len(inner_continuous_values[result_idx]) - 1

            prev_cont_value = inner_continuous_values[result_idx][0] # f_L_upperbd(X) = g_L(X) - <subgrad_H, X> = g_L(X) - h_L(X) = f_L(X)
            # X.float() is needed to avoid assertion being triggered due to difference between batched and single cross entropy loss evaluations,
            # since inner_continuous_values is set to Fvalues[nnz-1] in pgm while lovasz_extension(X) returns F_set(S) if X is of type long.
            # TODO: remove the check for iter==0 when done debugging
            assert isclose(
                prev_cont_value,
                continuous_obj_values[result_idx - 1] if iter > 0 else F_set.lovasz_extension(X.float()),
                rel_tol=_tol, abs_tol=_tol,
            ), "prev_cont_value should match the continuous obj value of the previous outer step."


        elif inner_solver == "mnp":
            # TODO: implement MNP
            raise NotImplementedError("MNP is not implemented yet.")
        else:
            raise ValueError(f"Inner solver {inner_solver} not supported. Must be 'pgm' or 'mnp'.")

        # TODO: alternatively use binary X corresponding to inner_best_set.
        X = inner_best_continuous_sol

        # compute lovasz extension of F at X (for logging and checking convergence) and round (for logging and getting current discrete sol).
        # TODO: if we use integral solutions, no need to keep track of continuous obj values since they'll be equal to discrete ones.
        subgradient_F, order, Fvalues, flops_subgrad_F, x_chain = F_set.subgradient_lovasz_extension(X, tie_breaker) # use same tie breaker?
        (F_round, S_round, x_round), (F_round_filtered, _, x_round_filtered) = F_set.round_lovasz_extension(
            order=order, Fvalues=Fvalues, auxiliary_input=x_chain,
            filter_prefixes=filter_prefixes, 
        )
        continuous_obj_values[result_idx] = F_set.lovasz_extension(X, subgradient_F, Fvalues)

        if continuous_obj_values[result_idx] > prev_cont_value + inner_duality_gaps[result_idx][-1]:
            logging.warning(
                f"Continuous obj value: {continuous_obj_values[result_idx]:.4f} is larger than previous one: "
                f"{prev_cont_value:.4f} + duality gap reached: {inner_duality_gaps[result_idx][-1]:.4f}. "
                "alpha used in decomposition of F should be increased to ensure it is a difference of DR-submodular functions."
            )

        if iter == 0:
            # discrete obj value of X before being updated matches the first inner discrete obj value if PGM uses same tie breaker
            discrete_obj_values[0] = inner_discrete_values[result_idx][0]
            discrete_obj_values_filtered[0] = inner_discrete_values_filtered[result_idx][0]
            continuous_obj_values[0] = prev_cont_value
            discrete_sols_filtered[0] = inner_discrete_sols_filtered[0]
            # include time/flops to evaluate objective in initialization time/flops
            # TODO: add flops for prefill to initial step flops as done in GCG if we do prefill later
            times[0] = initialization_time + inner_times[result_idx][0]
            flops[0] = inner_flops[result_idx][0]
            logging.info(
                f"DCA initialization: "
                f"Discrete obj value: {discrete_obj_values[0]}, "
                f"Discrete obj value filtered: {discrete_obj_values_filtered[0]}, "
                f"Continuous obj value: {continuous_obj_values[0]}"
            )

        # TODO: check if complement set is better, use that as current sol instead. See Prop G.8 in DSMin paper.
        discrete_obj_values[result_idx] = F_round
        discrete_obj_values_filtered[result_idx] = F_round_filtered
        discrete_sols_filtered[result_idx] = x_round_filtered
        # exclude initialization time/flops from first outer step time/flops
        times[result_idx] = time.time() - time_start - (times[0] if iter == 0 else 0.0)
        # flops_subgrad_H is 0 since current H doesn't involve a forward pass of the model, but keeping it to handle general case
        flops[result_idx] = sum(inner_flops[result_idx][1 if iter == 0 else 0:]) + flops_subgrad_H + flops_subgrad_F

        logging.info(
            f"DCA outer step {result_idx}: "
            f"Discrete obj value: {discrete_obj_values[result_idx]}, "
            f"Discrete obj value filtered: {discrete_obj_values_filtered[result_idx]}, "
            f"Continuous obj value: {continuous_obj_values[result_idx]}, "
            f"Inner duality gap reached: {inner_duality_gaps[result_idx][-1]}"
        )

        if prev_cont_value - continuous_obj_values[result_idx] <= outer_tol:
            unfiltered, filtered, flops_local_search = F_set.get_best_neighbors(
                S_round, filter_neighbors, set_neighbors_only=False, x=x_round, F_S=F_round
            )
            F_best_neighbor, S_best_neighbor, _ = unfiltered
            F_best_neighbor_filtered, _, best_neighbor_filtered = filtered
            # include local search time and flops
            times[result_idx] = time.time() - time_start - (times[0] if iter == 0 else 0.0)
            flops[result_idx] += flops_local_search

            if F_best_neighbor < F_round - _tol:
                restart_message = (
                    f"DCA converged after {result_idx} outer steps but not to a local min, restarting"
                    if outer_tol != inf else "Restarting"
                )
                logging.info(
                    f"{restart_message} from best neighbor with discrete obj value {F_best_neighbor:.4f} "
                    f"and discrete obj value filtered {F_best_neighbor_filtered:.4f}."
                )
                X = torch.zeros_like(X, dtype=torch.long)
                X[S_best_neighbor] = 1
                discrete_obj_values[result_idx] = F_best_neighbor
                # use current filtered discrete solution if better than best filtered neighbor
                discrete_obj_values_filtered[result_idx] = min(F_best_neighbor_filtered, F_round_filtered)
                discrete_sols_filtered[result_idx] = best_neighbor_filtered if F_best_neighbor_filtered < F_round_filtered else x_round_filtered
                # X is the binary matrix corresponding to R(best_neighbor), so f_L(X) = F_set(R(best_neighbor)) = F(M(R(best_neighbor))) = F_best_neighbor
                continuous_obj_values[result_idx] = F_best_neighbor 

            else:
                if outer_tol != inf:
                    logging.info(f"DCA converged after {result_idx} outer steps to a local min, stopping.")
                    break
                else:
                    logging.info(f"DCA solution at outer step {result_idx} is a local min, continuing from it.")

        time_start = time.time()

    # truncate to actual number of outer iterations executed
    discrete_obj_values = discrete_obj_values[:result_idx + 1]
    inner_discrete_values = inner_discrete_values[:result_idx + 1]
    discrete_obj_values_filtered = discrete_obj_values_filtered[:result_idx + 1]
    inner_discrete_values_filtered = inner_discrete_values_filtered[:result_idx + 1]
    continuous_obj_values = continuous_obj_values[:result_idx + 1]
    inner_continuous_values = inner_continuous_values[:result_idx + 1]
    inner_duality_gaps = inner_duality_gaps[:result_idx + 1]
    discrete_sols_filtered = discrete_sols_filtered[:result_idx + 1, :]
    times = times[:result_idx + 1]
    inner_times = inner_times[:result_idx + 1]
    flops = flops[:result_idx + 1]
    inner_flops = inner_flops[:result_idx + 1]

    return (
        discrete_obj_values,
        discrete_obj_values_filtered,
        continuous_obj_values,
        discrete_sols_filtered,
        times,
        flops,
        inner_discrete_values,
        inner_discrete_values_filtered,
        inner_continuous_values,
        inner_duality_gaps,
        inner_times,
        inner_flops,
    )
