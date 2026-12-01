"""Set function instances."""

from math import sqrt
import logging
import torch
from torch import Tensor

from .set_functions import LinearCombinationSetFn, SequentialSetFunction, SetFunction, SetFunctionState


class ZeroSetFn(SequentialSetFunction):
    """Identically zero set function F(S) = 0."""

    def __init__(self, n: int, b: int, device: torch.device):
        super().__init__(
            n, b, device, is_submodular=True, is_non_decreasing=True,
            is_non_increasing=True, max_abs_value=0.0,
        )

    def lovasz_L_bound(self) -> tuple[float, int]:
        return 0.0, 0

    def add_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return torch.zeros((), dtype=torch.float64, device=self.device), 0

    def remove_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return torch.zeros((), dtype=torch.float64, device=self.device), 0

    def _eval_batch(self, S_batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, int, None]:
        return torch.zeros(len(S_batch), dtype=torch.float64, device=self.device), 0, None

    def _eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, None]:
        return torch.zeros(order[0].numel(), dtype=torch.float64, device=self.device), 0, None

    def _eval_singletons(self) -> tuple[Tensor, int]:
        return torch.zeros((self.n, self.b), dtype=torch.float64, device=self.device), 0

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        return self.get_singleton_vals()


class ModularSetFn(SequentialSetFunction):
    """Modular set function F(S) = sum_{(i, j) in S} W[i, j] for a weight matrix W of shape (n, b)."""

    def __init__(self, W: Tensor):
        assert W.dim() == 2, "W must have shape (n, b)"
        super().__init__(
            W.shape[0], W.shape[1], W.device, is_submodular=True,
            is_non_decreasing=bool((W >= 0).all()),
            is_non_increasing=bool((W <= 0).all()),
        )
        self.W = W.double()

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

    def _eval_singletons(self) -> tuple[Tensor, int]:
        return self.W, 0

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        return self.W, 0


class QuadraticSetFn(SequentialSetFunction):
    """Quadratic set function F(S) = 0.5 * 1_S^T Q 1_S, with symmetric Q.

    Q has shape (n*b, n*b), with (i, j) represented by flat index i*b + j.
    """

    def __init__(self, Q: Tensor, n: int, b: int):
        assert Q.shape == (n * b, n * b), "Q must have shape (n*b, n*b)"
        assert torch.equal(Q, Q.T), "Q must be symmetric"
        self.Q = Q.double()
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
            n, b, Q.device, is_submodular=bool((off_diag <= 0).all()),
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

    def _eval_singletons(self) -> tuple[Tensor, int]:
        return self._half_diag.reshape(self.n, self.b), 0

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        # F(U) - F(U \ {u}) = Q[u, u]/2 + sum_{v != u} Q[u, v].
        marginals = (self._negative_row_sums + self._positive_row_sums) + self._half_diag
        return marginals.reshape(self.n, self.b), 0


class SquaredCardinalitySetFn(SequentialSetFunction):
    """Squared cardinality function F(S) = 0.5 * alpha * |S|^2."""

    def __init__(self, alpha: Tensor, n: int, b: int):
        super().__init__(
            n, b, alpha.device, is_submodular=bool(alpha <= 0),
            is_non_decreasing=bool(alpha >= 0), is_non_increasing=bool(alpha <= 0),
        )
        self.alpha = alpha.double()

    def lovasz_L_bound(self) -> tuple[float, int]:
        """Return the cached exact bound |alpha| sqrt(m(4m^2 - 1)/12), where m = n*b.

        Gradients of f_L are permutations of g such that g_j = alpha * (j - 1/2) for j in [m]
        """
        if self._lovasz_L_bound is None:
            m = self.n * self.b
            self._lovasz_L_bound = abs(self.alpha.item()) * sqrt(m * (4 * m * m - 1) / 12)
        return self._lovasz_L_bound, 0

    def add_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return self.alpha * (state.S[0].numel() + 0.5), 0

    def remove_marginal(self, state: SetFunctionState, u: tuple[int, int]) -> tuple[Tensor, int]:
        return -self.alpha * (state.S[0].numel() - 0.5), 0

    def _eval_batch(self, S_batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, int, None]:
        cardinalities = self.alpha.new_tensor([rows.numel() for rows, _ in S_batch])
        return 0.5 * self.alpha * cardinalities.square(), 0, None

    def _eval_chain(self, order: tuple[Tensor, Tensor]) -> tuple[Tensor, int, None]:
        cardinalities = torch.arange(
            1, order[0].numel() + 1, dtype=self.alpha.dtype, device=self.device
        )
        return 0.5 * self.alpha * cardinalities.square(), 0, None

    def _eval_singletons(self) -> tuple[Tensor, int]:
        return (0.5 * self.alpha).expand(self.n, self.b), 0

    def _eval_singletons_removal_marginals(self) -> tuple[Tensor, int]:
        return (self.alpha * (self.n * self.b - 0.5)).expand(self.n, self.b), 0

def setfn_submodular_decomp(
    F: SetFunction,
    alphas: Tensor,
    valid_alphas: bool = False,
) -> tuple[SetFunction, SetFunction]:
    """Decompose a set function F: 2^([n] x [b]) -> R into the difference of two submodular set functions G and H:
        
        F = G - H, with G = F + H and H(S) = 0.5 * 1_S^T Q 1_S

    where alphas is a symmetric (n b, n b) matrix of pair-specific lower bounds on submodularity violation
    for every distinct u_1, u_2 in [n] x [b]:

        F(S ∪ {u1}) - F(S) - F(S ∪ {u1,u2}) + F(S ∪ {u2}) >= alphas[u_1, u_2] for all S s.t. u_1, u_2 not in S
    or a scalar common lower bound (>= alphas for all distinct u_1, u_2)

    and Q = min(alphas, 0) if alphas is a matrix, or Q = min(alphas, 0) * 1 1^T if it is a scalar;
    H(S) = 0.5 min(alphas, 0) |S|^2 in this case.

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
        H = ZeroSetFn(F.n, F.b, F.device)
        if not F.is_submodular and valid_alphas:
            F.is_submodular = True
            F._lovasz_L_bound = None
        return F, H

    alphas = torch.clamp(alphas, max=0)

    if alphas.dim() == 0:
        H = SquaredCardinalitySetFn(alphas, F.n, F.b)
    else:
        H = QuadraticSetFn(alphas, F.n, F.b)
    G = LinearCombinationSetFn([F, H], [1.0, 1.0], is_submodular=valid_alphas)
    return G, H
