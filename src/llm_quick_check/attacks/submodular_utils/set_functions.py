"""Base class for set functions on [n] x [b]."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from math import inf
from typing import Any
import logging
import torch
from torch import Tensor

from .linear_combination import LinearCombinationMixin


def assert_valid_set(S: tuple[Tensor, Tensor], *, n: int, b: int, device: torch.device) -> None:
    """Validate a subset of [n] x [b] represented by paired row and column indices.

    S = (rows, cols) must contain 1D long tensors of equal length on device, with indices in
    [0, n-1] and [0, b-1], respectively. Pairs must be unique. 
    Empty tensors represent the empty set. 
    """
    rows, cols = S
    assert rows.dim() == cols.dim() == 1, "rows and cols must be 1D tensors"
    assert rows.dtype == cols.dtype == torch.long, "rows and cols must be of type long"
    assert rows.shape == cols.shape, "rows and cols must have the same length"
    assert rows.device == cols.device == device, "rows and cols must be on the expected device"
    assert ((rows >= 0) & (rows < n)).all(), "rows must have values in {0, ..., n - 1}"
    assert ((cols >= 0) & (cols < b)).all(), "cols must have values in {0, ..., b - 1}"
    assert (rows * b + cols).unique().numel() == rows.numel(), "(row, col) pairs must be unique"

class SetFunction(ABC):
    """Base class for set function F: 2^U -> R, U:= [n] x [b], with input sets represented by paired row and column indices.

    Public eval_* methods are wrappers for the private _eval_* methods, with inputs and outputs validated. 
    Subclasses should implement _eval_batch and can override _eval_chain and _eval_neighbors for efficiency.

    All evaluators return function values in self.dtype (float32 or float64).

    F is expected to be normalized, i.e., F(empty set) = 0, for use by the Lovasz utilities.

    Property flags (is_submodular, is_non_decreasing, is_non_increasing) record known properties; 
    False means the property is not assumed. Configure them and the optional max_abs_value 
    during construction; they are used in lovasz_L_bound and pgm_lovasz_set.
    Normally keep them fixed. If modified, clear _lovasz_L_bound.
    For monotone functions, lovasz_L_bound sets max_abs_value to |F(U)| if not provided.
    """

    def __init__(
        self, n: int, b: int, device: torch.device, *,
        dtype: torch.dtype = torch.float64,
        is_submodular: bool = False,
        is_non_decreasing: bool = False,
        is_non_increasing: bool = False,
        max_abs_value: float | None = None,
    ):
        assert n > 0 and b > 0, "n and b must be positive"
        assert dtype in (torch.float32, torch.float64), "dtype must be float32 or float64"
        assert max_abs_value is None or max_abs_value >= 0, "max_abs_value must be nonnegative"
        self.n = n
        self.b = b
        self.device = torch.device(device)
        self.dtype = dtype
        self.is_submodular = is_submodular
        self.is_non_decreasing = is_non_decreasing
        self.is_non_increasing = is_non_increasing
        self.max_abs_value = max_abs_value
        self._lovasz_L_bound: float | None = None
        self._singleton_vals: Tensor | None = None
        self._singleton_rmv_vals: Tensor | None = None

    @staticmethod
    def add_to_set(S: tuple[Tensor, Tensor], u: tuple[int, int]) -> tuple[Tensor, Tensor]:
        """Return new row/column tensors for S union {u}, without modifying S.

        u must not belong to S.
        """
        rows, cols = S
        row, col = u
        assert not ((rows == row) & (cols == col)).any(), "u must not belong to S"
        return (torch.cat((rows, rows.new_tensor([row]))),
                torch.cat((cols, cols.new_tensor([col]))))

    @staticmethod
    def remove_from_set(
        S: tuple[Tensor, Tensor], u: tuple[int, int], position: int | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return new row/column tensors for S minus {u}, without modifying S.

        u must belong to S. If supplied, position is the index of u in the
        paired row and column tensors of S.
        """
        rows, cols = S
        row, col = u
        if position is not None:
            assert (0 <= position < rows.numel() and
                    rows[position] == row and cols[position] == col), "position must point to u"
            return (torch.cat((rows[:position], rows[position + 1:])),
                    torch.cat((cols[:position], cols[position + 1:])))

        match = (rows == row) & (cols == col)
        assert match.any(), "u must belong to S"
        return rows[~match], cols[~match]

    def eval_single(self, S: tuple[Tensor, Tensor]) -> tuple[Tensor, int]:
        """Evaluate F(S) for S = {(rows[j], cols[j]) for j in range(len(rows))}.

        Args:
            S: Tuple (rows, cols) of 1D long tensors of equal length, listing distinct
                (row, col) pairs in S. Empty tensors represent the empty set.
        Returns:
            Fvalue: 0-dimensional tensor F(S).
            flops: flop count, int.
        """
        Fvalues, flops, _ = self.eval_batch([S])
        return Fvalues[0], flops

    def eval_batch(
        self, S_batch: list[tuple[Tensor, Tensor]]
    ) -> tuple[Tensor, int, object | None]:
        """Evaluate F on a batch of sets in [n] x [b].

        An empty batch returns an empty tensor of self.dtype, zero flops, and None without calling _eval_batch.

        Args:
            S_batch: List of batch_size (rows, cols) tuples of 1D long tensors.
                Each tuple represents a subset S^i of [n] x [b] of distinct
                (row, col) pairs. Empty tensors represent the empty set.
        Returns:
            Fvalues: Tensor of shape (batch_size,) with Fvalues[i] = F(S^i).
            flops: flop count, int.
            auxiliary_data: Subclass-defined auxiliary output, or None (default).
        """
        for S in S_batch:
            assert_valid_set(S, n=self.n, b=self.b, device=self.device)
        if not S_batch:
            return torch.empty(0, dtype=self.dtype, device=self.device), 0, None
        Fvalues, flops, auxiliary_data = self._eval_batch(S_batch)
        assert Fvalues.dtype == self.dtype, f"_eval_batch returned {Fvalues.dtype}, expected {self.dtype}"
        assert Fvalues.shape == (len(S_batch),), "_eval_batch must return one scalar per set"
        assert Fvalues.device == self.device, "_eval_batch must return values on self.device"
        return Fvalues, flops, auxiliary_data

    @abstractmethod
    def _eval_batch(
        self, S_batch: list[tuple[Tensor, Tensor]]
    ) -> tuple[Tensor, int, object | None]:
        """Evaluate a validated, nonempty batch; return values, flops, and auxiliary data.

        Functions without auxiliary data return None instead.
        """

    def __call__(
        self, S: tuple[Tensor, Tensor] | list[tuple[Tensor, Tensor]]
    ) -> tuple[Tensor, int] | tuple[Tensor, int, object | None]:
        if isinstance(S, tuple):
            return self.eval_single(S)
        assert isinstance(S, list), "S must be a set tuple or a list of set tuples"
        return self.eval_batch(S)

    def eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, object | None]:
        """Evaluate F(S^i) for the chain of inputs S^i = S^{i-1} U {(rows[i-1], cols[i-1])}
           for i in [m], m length of rows/cols (empty set not included)

        Default: evaluate all S^i's via _eval_batch. Override _eval_chain for more efficient evaluation.
        _eval_chain must handle empty chains because auxiliary data varies by subclass,
        return empty values and zero flops without objective evaluation.


        Args:
            order: Tuple (rows, cols) of 1D long tensors of length m <= n * b, listing distinct
                elements in chain order. 

        Returns:
            Fvalues: Tensor of shape (m,) with Fvalues[i] = F(S^{i+1}) (F(empty set) not included).
            flops: flop count, int.
            auxiliary_data: Optional auxiliary output defined by the subclass, or None (default).
        """
        assert_valid_set(order, n=self.n, b=self.b, device=self.device)
        m = order[0].numel()
        Fvalues, flops, auxiliary_data = self._eval_chain(order)
        assert Fvalues.dtype == self.dtype, f"_eval_chain returned {Fvalues.dtype}, expected {self.dtype}"
        assert Fvalues.shape == (m,), "_eval_chain must return one scalar per chain step"
        assert Fvalues.device == self.device, "_eval_chain must return values on self.device"
        return Fvalues, flops, auxiliary_data

    def _eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, object | None]:
        """Evaluate validated chain of sets in one batch."""
        rows, cols = order
        if rows.numel() == 0:
            return self.eval_batch([])
        S_batch = [(rows[:t + 1], cols[:t + 1]) for t in range(rows.numel())]
        return self._eval_batch(S_batch)

    def subgradient_lovasz_extension(
        self, X: Tensor, tie_breaker: Tensor | None = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor], Tensor, int, object | None]:
        """Compute the vector g_i = F(S^i) - F(S^i-1) where S^i = S^{i-1} U {(rows[i-1], cols[i-1])} 
        where rows and cols correspond to the flattened descending order of X.

        For submodular F, the vector g is a subgradient of its Lovasz extension (Edmond's greedy algorithm)
        For F approximately submodular, y is an approximate subgradient. 
        F is assumed normalized: F(empty set) = 0.

        Args:
            X: Tensor of shape (n, b).
            tie_breaker: Optional tensor of shape (n, b), used to break ties when sorting
            X.flatten() in descending order. If not provided, original order is used.
        Returns:
            subgradient: Tensor of shape (n, b); vector g reshaped
            order: Tuple (rows, cols) of long tensors of length n * b giving the evaluated order.
            Fvalues: Tensor of length n * b with Fvalues[i] = F(S^{i+1}) (F(emptyset) not included).
            flops: Flop count reported by chain evaluation, int.
            auxiliary_data: Optional subclass-defined output from eval_chain,
                passed through unchanged.
        """
        assert X.shape == (self.n, self.b), "X must have shape (n, b)"
        assert X.device == self.device, "X must be on self.device"
        if tie_breaker is not None:
            assert tie_breaker.shape == X.shape, "tie_breaker must be the same shape as X"
            assert tie_breaker.device == X.device, "tie_breaker must be on the same device as X"

        if tie_breaker is None:
            sorted_idx = torch.argsort(X.flatten(), descending=True, stable=True)
        else:
            sorted_idx = torch.argsort(tie_breaker.flatten(), descending=True, stable=True)
            sorted_idx = sorted_idx[torch.argsort(X.flatten()[sorted_idx], descending=True, stable=True)]
        order = torch.unravel_index(sorted_idx, X.shape) # both (n x b, )
        rows, cols = order

        Fvalues, flops, auxiliary_data = self.eval_chain(order)
        subgradient = torch.empty((self.n, self.b), dtype=Fvalues.dtype, device=self.device)
        subgradient[rows, cols] = torch.diff(Fvalues, prepend=Fvalues.new_zeros(1))
        return subgradient, order, Fvalues, flops, auxiliary_data

    def lovasz_extension(self, X: Tensor, subgradient: Tensor | None = None, Fvalues: Tensor | None = None) -> float:
        """Evaluate the Lovasz extension f_L of F at X (n x b tensor): f_L(X) = <X, subgradient>

        If subgradient is not provided, compute it with subgradient_lovasz_extension.
        If X is of type long, it is assumed to be a binary matrix, then f_L(X) = F(S) where S
        is the set of non-zeros indices in X. Return F(S) or Fvalues[nnz-1] if Fvalues is provided, for better numerical accuracy.
        """
        if X.dtype == torch.long:
            assert ((X == 0) | (X == 1)).all().item(), "X must be a binary matrix"
            nnz = int(X.sum().item())
            if nnz == 0:
                return 0.0  # F is normalized: F(empty set) = 0.

            if Fvalues is not None:
                # normally this should match F(S), but not for loss based on cross entropy
                # because of difference between batched and single logits
                return Fvalues[nnz-1].item()

            S = X.nonzero(as_tuple=True)
            value, _ = self.eval_single(S)
            return value.item()

        if subgradient is None:
            subgradient = self.subgradient_lovasz_extension(X)[0]

        return (X * subgradient).sum().item()

    def round_lovasz_extension(
        self,
        X: Tensor | None = None,
        order: tuple[Tensor, Tensor] | None = None,
        Fvalues: Tensor | None = None,
        auxiliary_input: object | None = None,
        filter_prefixes: Callable[[object | None], list[int]] | None = None,
    ) -> tuple[
        tuple[float, tuple[Tensor, Tensor] | None, object | None],
        tuple[float, tuple[Tensor, Tensor] | None, object | None],
    ]:
        """Round X in [0,1]^n x b to a subset S_min of [n] x [b].

        The unfiltered minimum satisfies F(S_min) <= f_L(X). The filtered minimum
        is selected over eligible prefixes S^i.
        If order or Fvalues are missing, compute them and auxiliary_input with
        subgradient_lovasz_extension.

        Args:
            X: Optional tensor of shape (n, b). Required if order or Fvalues are missing.
            order: Optional tuple (rows, cols) of 1D long tensors of length n * b, corresponding to the flattened
                descending order of X.
            Fvalues: Optional 1D tensor of length n * b with Fvalues[i] = F(S^{i+1}) (F(emptyset) not included).
            auxiliary_input: Optional subclass-defined cached output from eval_chain, passed to 
                _round_auxiliary_output.
            filter_prefixes: Optional callback called once with auxiliary_input.
                Returns a list of prefix indices in 0... n * b, with zero representing the empty set.
                An empty result retains none; no callback retains all prefixes.
        Returns:
            unfiltered: (F_min, S_min, auxiliary_output) over all prefixes.
            filtered: Same tuple over eligible prefixes, or the unfiltered result
                if filter_prefixes is None. If no prefix is eligible, F_min=inf and S_min=None.
            Each S_min is a pair of tensors (rows, cols). auxiliary_output is the subclass-defined 
            output of _round_auxiliary_output, or None by default.
        """
        if order is None or Fvalues is None:
            assert X is not None, "X must be provided if order or Fvalues are not provided"
            _, order, Fvalues, _, auxiliary_input = self.subgradient_lovasz_extension(X)

        rows, cols = order
        values = torch.cat([Fvalues.new_zeros(1), Fvalues])

        def select(eligible_prefixes=None):
            eligible_values = values if eligible_prefixes is None else values[eligible_prefixes]
            if eligible_values.numel() == 0:
                logging.warning("No prefixes of current X are retained after filtering.")
                F_min, min_idx = inf, -1
            else:
                F_min, min_idx = eligible_values.min(dim=0)
                min_idx = min_idx.item() if eligible_prefixes is None else eligible_prefixes[min_idx.item()]
                F_min = F_min.item()

            S_min = None if min_idx < 0 else (rows[:min_idx], cols[:min_idx])
            auxiliary_output = self._round_auxiliary_output(min_idx, auxiliary_input)
            return F_min, S_min, auxiliary_output

        unfiltered = select()
        filtered = unfiltered if filter_prefixes is None else select(filter_prefixes(auxiliary_input))
        return unfiltered, filtered

    def _round_auxiliary_output(self, min_idx: int, auxiliary_input: object | None) -> object | None:
        """Select auxiliary output for rounding; zero min_idx means empty set, -1 means no eligible prefix."""
        return None

    def get_singleton_vals(self) -> tuple[Tensor, int]:
        """Evaluate and cache F({u}) for all u in U or return cached values if available.

        Values have shape (n, b); reusing cached values returns zero flops.
        """
        if self._singleton_vals is None:
            self._singleton_vals, flops = self._eval_singletons()
            assert self._singleton_vals.dtype == self.dtype, f"_eval_singletons returned {self._singleton_vals.dtype}, expected {self.dtype}"
            return self._singleton_vals, flops
        return self._singleton_vals, 0

    def _eval_singletons(self) -> tuple[Tensor, int]:
        """Evaluate F({(u)}) in one batched call and return values of shape (n, b)."""
        flat_idx = torch.arange(self.n * self.b, device=self.device, dtype=torch.long)
        rows, cols = flat_idx // self.b, flat_idx % self.b
        S_batch = [(r.view(1), c.view(1)) for r, c in zip(rows, cols)]
        singleton_vals, flops, _ = self._eval_batch(S_batch)
        return singleton_vals.reshape(self.n, self.b), flops

    def get_singleton_removal_marginals(self) -> tuple[Tensor, int]:
        r"""Evaluate and cache F(U) - F(U \ {u}) for all u in U or return cached values if available.

        Values have shape (n, b); reusing cached values returns zero flops.
        """
        if self._singleton_rmv_vals is None:
            self._singleton_rmv_vals, flops = self._eval_singletons_removal_marginals()
            assert self._singleton_rmv_vals.dtype == self.dtype, f"_eval_singletons_removal_marginals returned {self._singleton_rmv_vals.dtype}, expected {self.dtype}"
            return self._singleton_rmv_vals, flops
        return self._singleton_rmv_vals, 0

    # TODO: cache ground set value
    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        r"""Evaluate F(U) - F(U \ {u}) in one batched call and return values of shape (n, b)."""
        flat_idx = torch.arange(self.n * self.b, device=self.device, dtype=torch.long)
        ground_set = (flat_idx // self.b, flat_idx % self.b)
        S_batch = [ground_set, *self._build_neighbors(ground_set, canonical_ground_set=True)]
        values, flops, _ = self._eval_batch(S_batch)
        return (values[0] - values[1:]).reshape(self.n, self.b), flops

    def lovasz_L_bound(self) -> tuple[float, int]:  # used in pgm and DCA
        r"""Compute and cache a Euclidean Lipschitz bound for the Lovasz extension of normalized F.

        If F is monotone (non-decreasing or non-increasing), L <= |F(U)|.
        If F is submodular, L <= min{3 max_S |F(S)|, sqrt(sum_{u} max{|F({u})|, |F(u | U \ u)|}^2)}.
        If F is non-decreasing submodular, L <= min{ F(U), sqrt(sum_{u} F({u})^2)}
        If F is non-increasing submodular, L <= min{-F(U), sqrt(sum_{u} F(u | U \ u)^2)}
        If F is neither monotone nor submodular, return submodular bound as heuristic.

        self.max_abs_value is an optional upper bound on max_S |F(S)| configured at construction.
        For monotone F, reuse it when provided; otherwise evaluate and store |F(U)|.
        The bound 3 * self.max_abs_value is only applied if it's provided and F is non-monotone.

        Reuse cached singleton marginal values or evaluate and cache them via get_singleton_vals
        and get_singleton_removal_marginals. Compute and cache the bound on the first call.
        Subsequent calls return the cached bound with zero evaluation flops.
        """
        monotone = self.is_non_decreasing or self.is_non_increasing
        flops_L = 0
        L = self._lovasz_L_bound

        if L is None:
            L = inf
            if monotone:
                if self.max_abs_value is None:
                    ground_set = torch.unravel_index(
                        torch.arange(self.n * self.b, device=self.device), (self.n, self.b)
                    )
                    ground_value, flops_L = self.eval_single(ground_set)
                    self.max_abs_value = abs(ground_value.item())
                L = self.max_abs_value
            elif self.max_abs_value is not None:
                L = 3 * self.max_abs_value

            if self.is_submodular or not monotone:
                if self.is_submodular and self.is_non_decreasing:
                    marginal_bounds, flops = self.get_singleton_vals()
                elif self.is_submodular and self.is_non_increasing:
                    marginal_bounds, flops = self.get_singleton_removal_marginals()
                else:
                    singleton_vals, flops_singletons = self.get_singleton_vals()
                    singleton_rmv_vals, flops_singletons_rmv = self.get_singleton_removal_marginals()
                    marginal_bounds = torch.maximum(singleton_vals.abs(), singleton_rmv_vals.abs())
                    flops = flops_singletons + flops_singletons_rmv
                flops_L += flops
                L = min(L, torch.linalg.vector_norm(marginal_bounds, ord=2).item())

            self._lovasz_L_bound = L
        return L, flops_L

    def eval_all_pairs(self) -> tuple[Tensor, Tensor, Tensor, int]:
        """Evaluate F({u1, u2}) for all u1 = (i1, j1), u2 = (i2, j2) in [n] x [b]
        with u_1 != u_2, in one batched call.

        Returns:
            pair_vals: Tensor of shape (num_pairs,) with num_pairs = n * b * (n * b - 1) / 2 and
                pair_vals[p] = F({u1, u2}) for the p-th (u1, u2) pair.
            rows: Tensor of shape (2, num_pairs) with rows[0, p] = i1, rows[1, p] = i2.
            cols: Tensor of shape (2, num_pairs) with cols[0, p] = j1, cols[1, p] = j2.
            flops: flop count, int.
        """
        nb = self.n * self.b
        # enumerate all pairs of flattened indices u1, u2 in [n * b] with u1 < u2
        flat_pair_idx = torch.triu_indices(nb, nb, offset=1, device=self.device)  # (2, num_pairs)
        idx_v1, idx_v2 = flat_pair_idx[0], flat_pair_idx[1]

        rows_v1, cols_v1 = idx_v1 // self.b, idx_v1 % self.b
        rows_v2, cols_v2 = idx_v2 // self.b, idx_v2 % self.b

        rows_list = list(torch.stack([rows_v1, rows_v2], dim=1).unbind(0))
        cols_list = list(torch.stack([cols_v1, cols_v2], dim=1).unbind(0))
        pair_vals, flops, _ = self.eval_batch(list(zip(rows_list, cols_list)))
        rows = torch.stack([rows_v1, rows_v2], dim=0)
        cols = torch.stack([cols_v1, cols_v2], dim=0)
        return pair_vals, rows, cols, flops

    def get_best_neighbors(
        self,
        S: tuple[Tensor, Tensor],
        filter_neighbors: Callable[[object | None], list[int]] | None = None,
        F_S: float | Tensor | None = None,
    ) -> tuple[
        tuple[float, tuple[Tensor, Tensor], object | None],
        tuple[float, tuple[Tensor, Tensor] | None, object | None],
        int,
    ]:
        """Get the best neighbor of S for F, i.e., argmin_{i, j} F(S ± (i, j))

        For each (i, j) in [n] x [b], if (i, j) is not in S, add it to S, otherwise remove
        it. This gives exactly n * b distinct neighbors.

        Args:
            S: Tuple (rows, cols) of 1D long tensors representing a subset of [n] x [b].
            filter_neighbors: Optional callback taking auxiliary_data and returning
                eligible neighbor indices. Index i * b + j corresponds to adding or
                removing (i, j).
            F_S: Optional cached F(S) as a float or scalar tensor.
        Returns:
            unfiltered: (F_min, S_min, auxiliary_output) over all neighbors. Ties select
                the smallest index. auxiliary_output is the entry of auxiliary_data
                for S_min, or None if unavailable.
            filtered: Same tuple over eligible neighbors, with ties broken in filter order.
                Same as unfiltered if filtering is disabled. If no neighbor is eligible,
                return (inf, None, None).
            flops: Flop count for evaluating all neighbors, int.
        """
        assert_valid_set(S, n=self.n, b=self.b, device=self.device)
        if F_S is not None:
            F_S = torch.as_tensor(F_S, dtype=self.dtype, device=self.device)
        S_neighbors = []
        values, flops, auxiliary_data = self._eval_neighbors(S, S_neighbors, F_S=F_S)
        assert values.dtype == self.dtype, f"_eval_neighbors returned {values.dtype}, expected {self.dtype}"
        assert values.shape == (self.n * self.b,), "_eval_neighbors must return values for all n * b distinct neighbors"
        S_neighbor_at = lambda idx: S_neighbors[idx] if S_neighbors else self._neighbor(S, idx)
        unfiltered, filtered = self._select_best_neighbors(
            values, auxiliary_data, filter_neighbors, S_neighbor_at
        )
        return unfiltered, filtered, flops

    @staticmethod
    def _select_best_neighbors(
        values: Tensor,
        auxiliary_data: Any | None,
        filter_neighbors: Callable[[object | None], list[int]] | None,
        neighbor_at: Callable[[int], tuple[Tensor, Tensor]],
    ):
        """Select both minima and retrieve the winning sets by index."""
        def select(eligible_indices=None):
            eligible_values = values if eligible_indices is None else values[eligible_indices]
            if eligible_values.numel() == 0:
                logging.warning("No neighbors of current S are retained after filtering.")
                return inf, None, None
            F_min, min_idx = eligible_values.min(dim=0)
            min_idx = min_idx.item() if eligible_indices is None else eligible_indices[min_idx.item()]
            auxiliary_output = None if auxiliary_data is None else auxiliary_data[min_idx]
            return F_min.item(), neighbor_at(min_idx), auxiliary_output

        unfiltered = select()
        filtered = unfiltered if filter_neighbors is None else select(filter_neighbors(auxiliary_data))
        return unfiltered, filtered

    def _eval_neighbors(
        self, S: tuple[Tensor, Tensor], S_neighbors: list[tuple[Tensor, Tensor]] | None = None,
        F_S: Tensor | None = None,
    ) -> tuple[Tensor, int, Any | None]:
        r"""Evaluate F on the n * b distinct neighbors S ± (i, j) for all (i, j) in [n] x [b]
        in one batch.

        Args:
            S: Validated set represented by (rows, cols).
            S_neighbors: Optional list of the n * b neighbors of S in flattened (i, j)
                order, each represented by (rows, cols). If None, construct a new list.
                Fill an empty list in place or use a populated list as supplied.
            F_S: Cached F(S), unused when evaluating neighbors directly not via marginals.
        Returns:
            Fvalues: Tensor of shape (n * b,). For u = (i, j),
                Fvalues[i * b + j] = F(S ∪ {u}) if u is absent from S,
                                     F(S \ {u}) if u is present in S.
            flops: Flop count, int.
            auxiliary_data: Optional auxiliary output indexed in the same order as Fvalues.
        """
        if S_neighbors is None:
            S_neighbors = self._build_neighbors(S)
        elif not S_neighbors: 
            # Fill the empty list in place to be reused.
            S_neighbors.extend(self._build_neighbors(S))
        return self._eval_batch(S_neighbors)

    def _build_neighbors(
        self, S: tuple[Tensor, Tensor], *, canonical_ground_set: bool = False
    ) -> list[tuple[Tensor, Tensor]]:
        """Return the list of neighbors of S in flattened (i, j) order.

        Set canonical_ground_set only when S is the full set with (i, j) at position i * b + j.
        """
        if not canonical_ground_set:
            positions: list[list[int | None]] = [[None] * self.b for _ in range(self.n)]
            for position, (i, j) in enumerate(torch.stack(S, dim=1).tolist()):
                positions[i][j] = position

        neighbors = []
        for i in range(self.n):
            for j in range(self.b):
                position = i * self.b + j if canonical_ground_set else positions[i][j]
                if position is None:
                    neighbors.append(self.add_to_set(S, (i, j)))
                else:
                    neighbors.append(self.remove_from_set(S, (i, j), position=position))
        return neighbors

    def _neighbor(self, S: tuple[Tensor, Tensor], idx: int) -> tuple[Tensor, Tensor]:
        """Return a new set with (i, j) removed if present or added if absent, where idx = i * b + j."""
        rows, cols = S
        i, j = divmod(idx, self.b)
        if ((rows == i) & (cols == j)).any():
            return self.remove_from_set(S, (i, j))
        return self.add_to_set(S, (i, j))


@dataclass
class SetFunctionState:
    """State to use with SequentialSetFunction

    Contains a mutable set, its function value, and optional subclass-specific cache.
    """

    S: tuple[Tensor, Tensor]
    value: Tensor
    cache: object | None = None


class SequentialSetFunction(SetFunction):
    """Base class for sequential set function F: 2^U -> R, U:= [n] x [b]

    Override add_marginal/remove_marginal for a more efficient implentation,
    and init_state and add/remove to initialize and maintain any objective cache.
    _eval_chain, _eval_neighbor_marginals and _eval_singletons_removal_marginals 
    use these methods; override them for a more efficient implentation.
    """

    def init_state(
        self, S: tuple[Tensor, Tensor], F_S: Tensor | None = None,
    ) -> tuple[SetFunctionState, int]:
        """Return (state, flops), retaining S without copying.

        Use the cached scalar tensor F_S when supplied, otherwise evaluate F(S).
        Override to initialize additional caches.
        Callers must not mutate S's tensors while the state is in use.
        """
        flops = 0
        if F_S is None:
            F_S, flops = self.eval_single(S)
        return SetFunctionState(S, F_S), flops

    def add_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        """Return (F(S U {u}) - F(S), flops) without changing state; u must not be in S."""
        value, flops = self.eval_single(self.add_to_set(state.S, u))
        return value - state.value, flops

    def remove_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        r"""Return (F(S \ {u}) - F(S), flops) without changing state; u must be in S."""
        value, flops = self.eval_single(self.remove_from_set(state.S, u))
        return value - state.value, flops

    def add(self, state: SetFunctionState, u: tuple[int, int], marginal: Tensor) -> None:
        """Add u and update state.value using the supplied marginal value (computed with add_marginal).

        u must not belong to S. Subclasses with caches must update them here.
        """
        state.S = self.add_to_set(state.S, u)
        state.value = state.value + marginal

    def remove(self, state: SetFunctionState, u: tuple[int, int], marginal: Tensor) -> None:
        """Remove u and update state.value using the supplied marginal value (computed with remove_marginal).

        u must belong to S. Subclasses with caches must update them here.
        """
        state.S = self.remove_from_set(state.S, u)
        state.value = state.value + marginal

    def _eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, None]:
        """Evaluate a chain by accepting each incremental addition."""
        rows, cols = order
        m = rows.numel()
        if m == 0:
            return self.eval_batch([])

        first_set = rows[:1], cols[:1]
        state, flops = self.init_state(first_set)
        values = state.value.new_empty(m)
        values[0] = state.value
        for i in range(1, m):
            u = rows[i].item(), cols[i].item()
            marginal, step_flops = self.add_marginal(state, u)
            self.add(state, u, marginal)
            values[i] = state.value
            flops += step_flops
        return values, flops, None

    def _eval_neighbor_marginals(
        self, S: tuple[Tensor, Tensor], F_S: Tensor | None = None, return_F_S: bool = True,
    ) -> tuple[Tensor, int, Tensor | None]:
        """Return the (n, b) matrix of marginals F(S ± (i, j)) - F(S), total flops, and optionally F(S).

        Entry (i, j) is the change in F from removing (i, j) if present or adding it if absent.
        If return_F_S=False, the third result is None. 
        Flops include initializing the state at S and querying all marginals.
        """
        state, flops = self.init_state(S, F_S=F_S)
        if S[0].numel() == self.n * self.b:
            # S is the ground set, all moves are removals
            queries = [[self.remove_marginal] * self.b] * self.n
        else:
            queries = [[self.add_marginal] * self.b for _ in range(self.n)]
            for i, j in torch.stack(S, dim=1).tolist():
                queries[i][j] = self.remove_marginal

        marginals = state.value.new_empty((self.n, self.b))
        for i in range(self.n):
            for j in range(self.b):
                marginal, step_flops = queries[i][j](state, (i, j))
                marginals[i, j] = marginal
                flops += step_flops
        return marginals, flops, state.value if return_F_S else None

    def _eval_neighbors(
        self, S: tuple[Tensor, Tensor], S_neighbors: list[tuple[Tensor, Tensor]] | None = None,
        F_S: Tensor | None = None,
    ) -> tuple[Tensor, int, None]:
        marginals, flops, value = self._eval_neighbor_marginals(S, F_S=F_S)
        return value + marginals.flatten(), flops, None

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        r"""Return F(U) - F(U \ {u}), the negative of each remove_marginal."""
        indices = torch.arange(self.n * self.b, device=self.device)
        ground_set = (indices // self.b, indices % self.b)
        marginals, flops, _ = self._eval_neighbor_marginals(ground_set, return_F_S=False)
        return -marginals, flops


class LinearCombinationSetFn(LinearCombinationMixin[SetFunction], SetFunction):
    """Linear combination of set functions F_i: 2^([n] x [b]) -> R: F(S) = sum_{i=1} alpha_i F_i(S)

    SetFnReduction components must use the same reduction map (same map class and k)
    self.map holds the first such map, or None if no component has one.

    Property flags (is_submodular, is_non_decreasing, is_non_increasing) record known properties; 
    False means the property is not assumed. In this case, infer properties from component properties 
    and coefficient signs when possible.
    max_abs_value (float or None): Explicit bound, or infer sum_i |alpha_i| * F_i.max_abs_value
    when all nonzero-weight components have known bounds.
    """
    def __init__(
        self, set_fn_list: list[SetFunction], alphas: list[float], *,
        is_submodular: bool = False,
        is_non_decreasing: bool = False,
        is_non_increasing: bool = False,
        max_abs_value: float | None = None,
    ):
        self._init_linear_comb(set_fn_list, alphas)
        dtype = reduce(torch.promote_types, (F.dtype for F in set_fn_list))
        n = set_fn_list[0].n
        b = set_fn_list[0].b
        device = set_fn_list[0].device
        assert all(F.n == n for F in set_fn_list), "all set functions must have the same n"
        assert all(F.b == b for F in set_fn_list), "all set functions must have the same b"
        assert all(F.device == device for F in set_fn_list), "all set functions must be on the same device"
        active = [(F, alpha) for F, alpha in zip(set_fn_list, alphas) if alpha != 0]
        if max_abs_value is None and all(F.max_abs_value is not None for F, _ in active):
            max_abs_value = sum(abs(alpha) * F.max_abs_value for F, alpha in active)
        # TODO: add is_supermodular flag & update this
        is_submodular = is_submodular or all(alpha > 0 and F.is_submodular for F, alpha in active)
        is_non_decreasing = is_non_decreasing or all(
            F.is_non_decreasing if alpha > 0 else F.is_non_increasing
            for F, alpha in active
        )
        is_non_increasing = is_non_increasing or all(
            F.is_non_increasing if alpha > 0 else F.is_non_decreasing
            for F, alpha in active
        )
        super().__init__(
            n, b, device,
            dtype=dtype,
            max_abs_value=max_abs_value,
            is_submodular=is_submodular,
            is_non_decreasing=is_non_decreasing,
            is_non_increasing=is_non_increasing,
        )

        mapped = [F for F in self.functions if getattr(F, "map", None) is not None]
        self._mapped_fn = mapped[0] if mapped else None
        self.map = self._mapped_fn.map if mapped else None

        # With the dimension/device checks above, matching class and k is enough
        # for currently implemented maps. In general, we'd need to check if maps' weights match.
        assert all(
            type(F.map) is type(self.map) and F.map.k == self.map.k for F in mapped
        ), "All set function reductions must use the same reduction map (same map class and k)"

    def _eval_batch(self, S_batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, int, object | None]:
        """Evaluate components independently and retain the first auxiliary output."""
        return self._eval_linear_comb_with_auxiliary(
            lambda F, _: F._eval_batch(S_batch), share_auxiliary=False
        )

    def lovasz_L_bound(self) -> tuple[float, int]:
        """Cache min(parent bound, sum_i |alpha_i| L_i), counting all evaluation flops.

        Zero-weight components are skipped in the sum. Component heuristics remain heuristic.
        """
        if self._lovasz_L_bound is not None:
            return self._lovasz_L_bound, 0

        L, flops_L = super().lovasz_L_bound()
        component_bound = 0.0
        for F, alpha in zip(self.functions, self.alphas):
            if alpha != 0:
                L_component, flops_component = F.lovasz_L_bound()
                component_bound += abs(alpha) * L_component
                flops_L += flops_component
        self._lovasz_L_bound = min(L, component_bound)
        return self._lovasz_L_bound, flops_L

    def _eval_singletons(self) -> tuple[Tensor, int]:
        """Reuse components cached singleton_vals if available or evaluate and cache them."""
        return self._eval_linear_comb(lambda F: F.get_singleton_vals())

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        """Reuse components cached singleton_rmv_vals if available or evaluate and cache them."""
        return self._eval_linear_comb(lambda F: F.get_singleton_removal_marginals())

    def _eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, Tensor | None]:
        """Evaluate components independently and retain the first available x_chain, 
        which will be the same for all mapped components since they use same map"""
        # if there's multiple SetFnReduction, each would recompute x_chain 
        # this can be avoided by using SetFnReduction(LinearCombinationLatticeFn(...), ...)
        return self._eval_linear_comb_with_auxiliary(
            lambda F, _: F._eval_chain(order), share_auxiliary=False
        )

    def _eval_neighbors(
        self, S: tuple[Tensor, Tensor], S_neighbors: list[tuple[Tensor, Tensor]] | None = None,
        F_S: Tensor | None = None,
    ) -> tuple[Tensor, int, object | None]:
        """Combine values in set order, sharing explicit neighbors only when needed."""
        # The cached value belongs to the sum. Apply it once after combining marginals.
        if F_S is not None and all(isinstance(F, SequentialSetFunction) for F in self.functions):
            marginals, flops = self._eval_linear_comb(
                lambda F: F._eval_neighbor_marginals(S, return_F_S=False)[:2]
            )
            return F_S + marginals.flatten(), flops, None
        if S_neighbors is None:
            S_neighbors = []
        return self._eval_linear_comb_with_auxiliary(
            lambda F, _: F._eval_neighbors(S, S_neighbors), share_auxiliary=False
        )

    def _round_auxiliary_output(self, min_idx: int, auxiliary_input: object | None) -> object | None:
        """Return the first mapped component x_min, which will be the same for all mapped components"""
        if self._mapped_fn is None:
            return None
        return self._mapped_fn._round_auxiliary_output(min_idx, auxiliary_input)
