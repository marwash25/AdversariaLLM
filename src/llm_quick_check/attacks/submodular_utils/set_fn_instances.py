"""Set function instances."""

from math import sqrt
import logging
import torch
from torch import Tensor

from .set_functions import LinearCombinationSetFn, SequentialSetFunction, SetFunction, SetFunctionState


class ZeroSetFn(SequentialSetFunction):
    """Identically zero set function F(S) = 0."""

    def __init__(self, n: int, b: int, device: torch.device, *, dtype: torch.dtype = torch.float64):
        super().__init__(
            n, b, device, dtype=dtype, is_submodular=True, is_non_decreasing=True,
            is_non_increasing=True, max_abs_value=0.0,
        )

    def lovasz_L_bound(self) -> tuple[float, int]:
        return 0.0, 0

    def add_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return torch.zeros((), dtype=self.dtype, device=self.device), 0

    def remove_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return torch.zeros((), dtype=self.dtype, device=self.device), 0

    def _eval_batch(self, S_batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, int, None]:
        return torch.zeros(len(S_batch), dtype=self.dtype, device=self.device), 0, None

    def _eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, None]:
        return torch.zeros(order[0].numel(), dtype=self.dtype, device=self.device), 0, None

    def _eval_neighbor_marginals(
        self, S: tuple[Tensor, Tensor], F_S: Tensor | None = None, return_F_S: bool = True,
    ) -> tuple[Tensor, int, Tensor | None]:
        if F_S is None:
            F_S = torch.zeros((), dtype=self.dtype, device=self.device)
        return F_S.expand(self.n, self.b), 0, F_S if return_F_S else None

    def _eval_singletons(self) -> tuple[Tensor, int]:
        return torch.zeros((self.n, self.b), dtype=self.dtype, device=self.device), 0

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        return self.get_singleton_vals()


class ModularSetFn(SequentialSetFunction):
    """Modular set function F(S) = sum_{(i, j) in S} W[i, j] for a weight matrix W of shape (n, b)."""

    def __init__(self, W: Tensor, dtype: torch.dtype = torch.float64):
        assert W.dim() == 2, "W must have shape (n, b)"
        self.W = W.to(dtype)
        super().__init__(
            W.shape[0], W.shape[1], W.device, dtype=dtype, is_submodular=True,
            is_non_decreasing=bool((self.W >= 0).all()),
            is_non_increasing=bool((self.W <= 0).all()),
        )

    def lovasz_L_bound(self) -> tuple[float, int]:
        """Return the cached exact Lipschitz constant of f_L = ||W||_2 (l2 vector norm)."""
        if self._lovasz_L_bound is None:
            self._lovasz_L_bound = torch.linalg.vector_norm(self.W).item()
        return self._lovasz_L_bound, 0

    def add_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return self.W[u], 0

    def remove_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return -self.W[u], 0

    def _eval_batch(self, S_batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, int, None]:
        Fvalues = torch.stack([self.W[rows, cols].sum() for rows, cols in S_batch])
        return Fvalues, 0, None

    def _eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, None]:
        rows, cols = order
        return self.W[rows, cols].cumsum(0), 0, None

    def _eval_neighbor_marginals(
        self, S: tuple[Tensor, Tensor], F_S: Tensor | None = None, return_F_S: bool = True,
    ) -> tuple[Tensor, int, Tensor | None]:
        weights_in_S = self.W[S]
        marginals = self.W.clone()
        marginals[S] = -weights_in_S
        if F_S is None and return_F_S:
            F_S = weights_in_S.sum()
        return marginals, 0, F_S if return_F_S else None

    def _eval_singletons(self) -> tuple[Tensor, int]:
        return self.W, 0

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        return self.W, 0


class QuadraticSetFn(SequentialSetFunction):
    """Quadratic set function F(S) = 0.5 * 1_S^T Q 1_S, with symmetric Q.

    Q has shape (n*b, n*b), with (i, j) represented by flat index i*b + j.
    """

    def __init__(self, Q: Tensor, n: int, b: int, dtype: torch.dtype = torch.float64):
        assert Q.shape == (n * b, n * b), "Q must have shape (n*b, n*b)"
        assert torch.equal(Q, Q.T), "Q must be symmetric"
        self.Q = Q.to(dtype)
        # compute min and max marginals to deduce monotonicity of F
        off_diag = self.Q.clone()
        off_diag.fill_diagonal_(0)
        self._half_diag = 0.5 * self.Q.diagonal()
        self._negative_row_sums = off_diag.clamp(max=0).sum(dim=1)
        self._positive_row_sums = off_diag.clamp(min=0).sum(dim=1)
        # F(S + u) - F(S) = Q[u, u]/2 + sum_{v in S} Q[u, v].
        min_marginals = self._half_diag + self._negative_row_sums
        max_marginals = self._half_diag + self._positive_row_sums
        super().__init__(
            n, b, Q.device, dtype=dtype, is_submodular=bool((off_diag <= 0).all()),
            is_non_decreasing=bool((min_marginals >= 0).all()),
            is_non_increasing=bool((max_marginals <= 0).all()),
        )

    def lovasz_L_bound(self) -> tuple[float, int]:
        """Use the default bound for submodular functions, for non-submodular functions 
        use following valid bound: 

        L <=  sqrt{sum_u max{|min_S F(u | S)|, |max_S F(u | S)|}^2}.

        For monotone non-submodular functions, take the minimum with |F(U)|.
        """
        if self.is_submodular:
            return super().lovasz_L_bound()

        flops = 0
        if self._lovasz_L_bound is None:
            min_marginals = self._half_diag + self._negative_row_sums
            max_marginals = self._half_diag + self._positive_row_sums
            marginal_bounds = torch.maximum(min_marginals.abs(), max_marginals.abs())
            L = torch.linalg.vector_norm(marginal_bounds).item()
            if self.is_non_decreasing or self.is_non_increasing:
                default_L, flops = super().lovasz_L_bound() # this is simply computing |F(U)|
                L = min(L, default_L)
            self._lovasz_L_bound = L
        return self._lovasz_L_bound, flops

    def add_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        # Compute F(S + u) - F(S) = Q[u, u]/2 + sum_{v in S} Q[u, v]
        idx = u[0] * self.b + u[1]
        flat_indices = state.S[0] * self.b + state.S[1]
        return self.Q[idx, flat_indices].sum() + self._half_diag[idx], 0

    def remove_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        # Compute F(S \ {u}) - F(S) = - Q[u, u]/2 - sum_{v in S \ {u}} Q[u, v].
        idx = u[0] * self.b + u[1]
        flat_indices = state.S[0] * self.b + state.S[1]
        # Sum off-diagonal interactions first to preserve the diagonal term
        # when large positive and negative interactions cancel.
        return -(self.Q[idx, flat_indices[flat_indices != idx]].sum() + self._half_diag[idx]), 0

    def _eval_batch(self, S_batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, int, None]:
        flat_indices = [rows * self.b + cols for rows, cols in S_batch]
        return torch.stack([0.5 * self.Q[idx[:, None], idx[None, :]].sum() for idx in flat_indices]), 0, None

    def _eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, None]:
        flat_order = order[0] * self.b + order[1]
        Q_order = self.Q[flat_order[:, None], flat_order[None, :]]
        # Compute marginals: F(S^{i+1}) - F(S^i) = Q[u_i, u_i]/2 + sum_{j<i} Q[u_i, u_j].
        marginals = self._half_diag[flat_order] + Q_order.tril(diagonal=-1).sum(dim=1)
        return marginals.cumsum(0), 0, None

    def _eval_neighbor_marginals(
        self, S: tuple[Tensor, Tensor], F_S: Tensor | None = None, return_F_S: bool = True,
    ) -> tuple[Tensor, int, Tensor | None]:
        # Sum off-diagonal interactions with S before adding the diagonal term.
        idx = S[0] * self.b + S[1]
        selected_rows = self.Q[idx]
        selected_rows[torch.arange(idx.numel(), device=self.device), idx] = 0
        interactions = selected_rows.sum(dim=0)
        if F_S is None and return_F_S:
            # Summing over S counts each off-diagonal pair in S twice.
            F_S = self._half_diag[idx].sum() + 0.5 * interactions[idx].sum()
        marginals = self._half_diag + interactions
        marginals[idx] = -marginals[idx]
        return marginals.reshape(self.n, self.b), 0, F_S if return_F_S else None

    def _eval_singletons(self) -> tuple[Tensor, int]:
        return self._half_diag.reshape(self.n, self.b), 0

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        # F(U) - F(U \ {u}) = Q[u, u]/2 + sum_{v != u} Q[u, v].
        marginals = (self._negative_row_sums + self._positive_row_sums) + self._half_diag
        return marginals.reshape(self.n, self.b), 0

# TODO: remove this function if not used 
class WeightedCutSetFn(QuadraticSetFn):
    """Weighted Cut set function F(S) = 0.5 1_S^\top W 1_{U\setminus S} 

    Q is symmetric with zero diagonal and shape (n*b, n*b). 
    Flat index i*b + j represents element (i, j).

    F(S) = 0.5 * 1_S^T Q 1_S, with Q = (diag(W 1) - W). 
    The inherited self.Q stores this Laplacian, not the input weight matrix.
    """

    def __init__(self, Q: Tensor, n: int, b: int, *, dtype: torch.dtype = torch.float64):
        assert Q.shape == (n * b, n * b), "Q must have shape (n*b, n*b)"
        assert bool((Q.diagonal() == 0).all()), "Q must have zero diagonal"
        weights = Q.to(dtype)
        laplacian = -weights
        laplacian.diagonal().copy_(weights.sum(dim=1))
        super().__init__(laplacian, n, b, dtype=dtype)


class SquaredCardinalitySetFn(SequentialSetFunction):
    """Squared cardinality function F(S) = 0.5 * a * |S|^2."""

    def __init__(self, a: Tensor, n: int, b: int, *, dtype: torch.dtype = torch.float64):
        self.a = a.to(dtype)
        super().__init__(
            n, b, a.device, dtype=dtype, is_submodular=bool(self.a <= 0),
            is_non_decreasing=bool(self.a >= 0), is_non_increasing=bool(self.a <= 0),
        )

    def lovasz_L_bound(self) -> tuple[float, int]:
        """Return the cached exact bound |a| sqrt(m(4m^2 - 1)/12), where m = n*b.

        Subgradients of f_L are permutations of y such that y_j = a * (j - 1/2) for j in [m]
        """
        if self._lovasz_L_bound is None:
            m = self.n * self.b
            self._lovasz_L_bound = abs(self.a.item()) * sqrt(m * (4 * m * m - 1) / 12)
        return self._lovasz_L_bound, 0

    def add_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return self.a * (state.S[0].numel() + 0.5), 0

    def remove_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return -self.a * (state.S[0].numel() - 0.5), 0

    def _eval_batch(self, S_batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, int, None]:
        cardinalities = self.a.new_tensor([rows.numel() for rows, _ in S_batch])
        return 0.5 * self.a * cardinalities.square(), 0, None

    def _eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, None]:
        cardinalities = torch.arange(
            1, order[0].numel() + 1, dtype=self.a.dtype, device=self.device
        )
        return 0.5 * self.a * cardinalities.square(), 0, None

    def _eval_neighbor_marginals(
        self, S: tuple[Tensor, Tensor], F_S: Tensor | None = None, return_F_S: bool = True,
    ) -> tuple[Tensor, int, Tensor | None]:
        size = S[0].numel()
        marginals = (self.a * (size + 0.5)).expand(self.n, self.b).clone()
        marginals[S] = -self.a * (size - 0.5)
        if F_S is None and return_F_S:
            F_S = 0.5 * self.a * size**2
        return marginals, 0, F_S if return_F_S else None

    def _eval_singletons(self) -> tuple[Tensor, int]:
        return (0.5 * self.a).expand(self.n, self.b), 0

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        return (self.a * (self.n * self.b - 0.5)).expand(self.n, self.b), 0


# TODO: remove this function if not used 
class CardinalityCutSetFn(SequentialSetFunction):
    """Cardinality cut function F(S) = 0.5 * a * |S| * (n*b - |S|)."""

    def __init__(self, a: Tensor, n: int, b: int, dtype: torch.dtype = torch.float64):
        assert a.dim() == 0, "a must be a scalar tensor"
        self.a = a.to(dtype)
        is_zero = (n * b) == 1 or self.a.item() == 0
        super().__init__(
            n, b, a.device, dtype=dtype,
            is_submodular=is_zero or bool(self.a >= 0),
            is_non_decreasing=is_zero,
            is_non_increasing=is_zero,
        )

    def lovasz_L_bound(self) -> tuple[float, int]:
        """Exact bound |a| sqrt(m(m^2 - 1)/12), where m = n*b.

        Subgradients of f_L are permutations of y such that y_j = a*(m + 1 - 2*j)/2 for j in [m].
        """
        if self._lovasz_L_bound is None:
            m = self.n * self.b
            self._lovasz_L_bound = abs(self.a.item()) * sqrt(m * (m * m - 1) / 12)
        return self._lovasz_L_bound, 0

    def add_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return self.a * (0.5 * (self.n * self.b - 1) - state.S[0].numel()), 0

    def remove_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return self.a * (state.S[0].numel() - 0.5 * (self.n * self.b + 1)), 0

    def _eval_batch(self, S_batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, int, None]:
        cardinalities = self.a.new_tensor([rows.numel() for rows, _ in S_batch])
        return 0.5 * self.a * cardinalities * (self.n * self.b - cardinalities), 0, None

    def _eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, None]:
        cardinalities = torch.arange(
            1, order[0].numel() + 1, dtype=self.a.dtype, device=self.device
        )
        values = 0.5 * self.a * cardinalities * (self.n * self.b - cardinalities)
        return values, 0, None

    def _eval_neighbor_marginals(
        self, S: tuple[Tensor, Tensor], F_S: Tensor | None = None, return_F_S: bool = True,
    ) -> tuple[Tensor, int, Tensor | None]:
        size = S[0].numel()
        m = self.n * self.b
        marginals = (self.a * (0.5 * (m - 1) - size)).expand(self.n, self.b).clone()
        marginals[S] = self.a * (size - 0.5 * (m + 1))
        if F_S is None and return_F_S:
            F_S = 0.5 * self.a * size * (m - size)
        return marginals, 0, F_S if return_F_S else None

    def _eval_singletons(self) -> tuple[Tensor, int]:
        return (0.5 * self.a * (self.n * self.b - 1)).expand(self.n, self.b), 0

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        return (-0.5 * self.a * (self.n * self.b - 1)).expand(self.n, self.b), 0


def setfn_submodular_decomp(
    F: SetFunction,
    alphas: Tensor,
    *,
    valid_alphas: bool = False,
    use_cut: bool = False,
) -> tuple[SetFunction, SetFunction]:
    """Decompose a set function F: 2^([n] x [b]) -> R into the difference of two submodular set functions G and H:
        
        F = G - H, with G = F + H and H a quadratic set function

    where alphas is a symmetric (n b, n b) matrix of pair-specific lower bounds on submodularity violation
    for every distinct u_1, u_2 in [n] x [b]:

        F(S ∪ {u1}) - F(S) - F(S ∪ {u1,u2}) + F(S ∪ {u2}) >= alphas[u_1, u_2] for all S s.t. u_1, u_2 not in S
    or a scalar common lower bound (>= alphas for all distinct u_1, u_2)

    With use_cut=False, H is a QuadraticSetFn with Q = min(alphas, 0) if alphas is a matrix,
    or SquaredCardinalitySetFn with a = min(alphas, 0) if it is a scalar

    With use_cut=True, H is a WeightedCutSetFn with W = -min(alphas, 0)
    or CardinalityCutSetFn a = -min(alphas, 0) if it is a scalar. 

    Both G and H inherit F.dtype. Nonnegative bounds return a ZeroSetFn regardless of use_cut.

    Set valid_alphas to False if alphas are not true lower bounds but estimates. 

    Matrix indices flatten (i, j) to i*b + j.
    """
    assert alphas.dim() in (0, 2), "alphas must be a scalar or matrix tensor"
    assert alphas.device == F.device, "alphas and F must be on the same device"
    nonnegative_alphas = alphas >= 0
    if alphas.dim() == 2:
        nonnegative_alphas.fill_diagonal_(True)
    if bool(nonnegative_alphas.all()):
        logging.info("alphas >= 0 for all off-diagonals implies F is already submodular, returning F as G and zero set function as H")
        H = ZeroSetFn(F.n, F.b, F.device, dtype=F.dtype)
        if not F.is_submodular and valid_alphas:
            F.is_submodular = True
            F._lovasz_L_bound = None
        return F, H

    alphas = torch.clamp(alphas, max=0)

    if alphas.dim() == 0:
        H = (CardinalityCutSetFn(-alphas, F.n, F.b, dtype=F.dtype) if use_cut
             else SquaredCardinalitySetFn(alphas, F.n, F.b, dtype=F.dtype))
    elif use_cut:
        weights = -alphas
        weights.fill_diagonal_(0)
        H = WeightedCutSetFn(weights, F.n, F.b, dtype=F.dtype)
    else:
        H = QuadraticSetFn(alphas, F.n, F.b, dtype=F.dtype)
    G = LinearCombinationSetFn([F, H], [1.0, 1.0], is_submodular=valid_alphas)
    return G, H
