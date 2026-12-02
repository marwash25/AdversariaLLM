"""Unconstrained submodular maximization algorithms."""

from collections.abc import Callable
from math import inf
import time
import logging
import sys
from torch._tensor import Tensor
from typing import Any, ValuesView
import torch
from torch import Tensor
from tqdm import tqdm

from .setfn_reductions import SetFnReduction


def double_greedy_trials(
    F_set: SetFnReduction,
    randomized: bool = True,
    filter_lattice: Callable[[Tensor], list[int]] | None = None,
    num_trials: int = 1,
):
    """Run double greedy repeatedly and return only the winning trial's results.

    Select the largest unfiltered objective over all steps, retaining the first
    trial on ties. Returned times and FLOPs belong only to the winning trial.
    num_trials must be positive and must be 1 for the deterministic variant.
    Trials use successive draws from the current random state without reseeding.

    Returns the six outputs of double_greedy, followed by best_trial_idx,
    the zero-based index of the retained trial.
    """
    assert num_trials >= 1, "num_trials must be positive"
    assert randomized or num_trials == 1, "Deterministic double greedy requires num_trials == 1"
    # TODO: Store each trial's results as an inner-loop result, as we do with DCA.
    best_result = None
    for trial in range(num_trials):
        trial_suffix = f" trial {trial + 1}/{num_trials}" if num_trials > 1 else ""
        logging.info(f"Running {'randomized' if randomized else 'deterministic'} double greedy{trial_suffix}")
        result = double_greedy(F_set, randomized, filter_lattice)
        trial_value = max(result[0])
        if best_result is None or trial_value > best_value:
            best_result = result
            best_value = trial_value
            best_trial_idx = trial
    return (*best_result, best_trial_idx)


def double_greedy(
    F_set: SetFnReduction,
    randomized: bool = True,
    filter_lattice: Callable[[Tensor], list[int]] | None = None,
):
    """Maximize F_set by deterministic or randomized double greedy, i.e., 
    algorithms 1 and 2 respectively of the paper:

    @Article{Buchbinder2015,
    author    = {Buchbinder, Niv and Feldman, Moran and Seffi, Joseph and Schwartz, Roy},
    title     = {A tight linear time (1/2)-approximation for unconstrained submodular maximization},
    journal   = {SIAM Journal on Computing},
    year      = {2015},
    volume    = {44},
    number    = {5},
    pages     = {1384--1402},
    publisher = {SIAM},
    }


    Start with X empty and Y the full ground set [n] x [b]. Visit elements
    in row-major order, comparing a = F(X + u) - F(X) and b = F(Y - u) - F(Y).
    With randomized=0, add u to X if a >= b, otherwise remove u from Y.
    With randomized=1, add with probability a_+ / (a_+ + b_+) (prob 1 if a_+ = b_+ = 0).

    Only set function reductions are supported. 
    #TODO: add support for general set functions to use as inner solver with SupSub if we add it
    # otherwise replace 'auxiliary' with 'lattice_points' 
    If F_set is submodular with F_set(emptyset) + F_set(U) >= 0, the last iteration X=Y achieves 
    1/3-approximation with deterministic variant and 1/2-approximation in expectation with randomized variant.
    Submodularity also implies a+b>=0, so F_set(X) and F_set(Y) are nondecreasing (not true for non-sub)

    Args:
        F_set: SetFnReduction on [n] x [b].
        randomized: 0 for deterministic variant, 1 for randomized variant.
        filter_lattice: Optional callback accepting a lattice point of
            shape (n,), returning retained row indices. 

    Returns:
        obj_values: List of T floats, max(F(X), F(Y)) at each iteration.
        obj_values_filtered: largest eligible value among F(X) and F(Y) at each
            iteration, or -inf if neither set is eligible. Without filtering,
            this is obj_values itself.
        sols_filtered: List of T eligible sets as (rows, cols) tuples corresponding to 
            obj_values_filtered or obj_values if no filtering, or None for iterations where 
            neither set is eligible. 
        times: List of T wall-clock durations per iteration.
        flops: List of T objective-evaluation flop counts per iteration.
        auxiliary_sols_filtered: Tensor of shape (T, n) of lattice points corresponding to
            sols_filtered. Rejected iterations are left empty; ignore entries whose
            filtered objective is -inf.

    T = n*b + 1 includes initialization at index zero. 
    """
    time_start = time.time()
    indices = torch.arange(F_set.n * F_set.b, device=F_set.device)
    ground_set = (indices // F_set.b, indices % F_set.b)
    Y = ground_set
    X = (Y[0].new_empty(0), Y[1].new_empty(0))
    values, step_flops, auxiliary = F_set.eval_batch([X, Y])
    F_X, F_Y = values.tolist()
    filtering = filter_lattice is not None
    filtered_results = [None, None]

    T = F_set.n * F_set.b + 1
    obj_values = [0.0] * T
    obj_values_filtered = [-inf] * T if filtering else obj_values
    sols_filtered = [None] * T
    times = [0.0] * T
    flops = [0] * T
    auxiliary_sols_filtered = torch.empty((T, F_set.n), dtype=torch.long, device=F_set.device)

    def filter_solution(S, value, x):
        """Return the set, value, and lattice point, or their rejected placeholders."""
        eligible = bool(filter_lattice(x))
        return (S, value, x.clone()) if eligible else (None, -inf, x.new_empty(F_set.n))

    def record_iteration(iteration: int, changed: int | None = None) -> None:
        """Update filtered results, then store this iteration."""
        sets = [X, Y]
        values = [F_X, F_Y]
        selected = 0 if values[0] >= values[1] else 1
        obj_values[iteration] = values[selected]
        if filtering:
            if changed is None: # at initialization
                filtered_results[:] = [
                    filter_solution(X, F_X, auxiliary[0]),
                    filter_solution(Y, F_Y, auxiliary[1]),
                ]
            elif iteration == T - 1: # reuse the unchanged set's filtered result, since X = Y.
                filtered_results[changed] = filtered_results[1 - changed]
            else:
                filtered_results[changed] = filter_solution(sets[changed], values[changed], auxiliary[changed])
            S, S_value, S_auxiliary = max(filtered_results, key=lambda result: result[1])
            obj_values_filtered[iteration] = S_value
        else:
            S, S_auxiliary = sets[selected], auxiliary[selected]
        if S is not None:
            sols_filtered[iteration] = tuple[Tensor | Any, ...](index.clone() for index in S)
            auxiliary_sols_filtered[iteration] = S_auxiliary
        flops[iteration] = step_flops
        times[iteration] = time.time() - time_start

    rows, cols = ground_set
    rows, cols = rows.tolist(), cols.tolist()
    record_iteration(0)

    for iteration, u in enumerate(
        (pbar := tqdm(zip(rows, cols), total=T - 1, file=sys.stdout)), start=1
    ):
        time_start = time.time()
        added = F_set.add_to_set(X, u)
        removed = F_set.remove_from_set(Y, u)
        candidate_values, step_flops, candidate_auxiliary = F_set.eval_batch(
            [added, removed]
        )
        F_added, F_removed = candidate_values.tolist()

        a, b = F_added - F_X, F_removed - F_Y
        if randomized:
            a, b = max(a, 0.), max(b, 0.)
            probability = 1. if a == b == 0. else a / (a + b)
            add_element = torch.rand(()) < probability
        else:
            add_element = a >= b

        if add_element:
            X, F_X = added, F_added
            changed = 0
        else:
            Y, F_Y = removed, F_removed
            changed = 1
        auxiliary[changed] = candidate_auxiliary[changed]
        record_iteration(iteration, changed)
        pbar.set_postfix({
            "Obj value": obj_values[iteration],
            "Obj value filtered": obj_values_filtered[iteration],
        })

    return (obj_values, obj_values_filtered, sols_filtered, times, flops,
            auxiliary_sols_filtered)
