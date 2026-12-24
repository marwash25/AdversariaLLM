"""
Lattice function instances.
"""

import torch
from torch import Tensor
import logging
from .lattice_functions import LatticeFunction, SequentialLatticeFunction, LinearCombinationLatticeFn, make_zero_lattice_fn


# TODO: add a separate SquaredSumLatticeFn class to handle the constant matrix case
# as done for SquaredCardinalitySetFn, since it's anyway handled separately in every 
# method of this class.
class QuadraticLatticeFn(SequentialLatticeFunction):
    """Quadratic lattice function F(x) = 0.5 * x^T Q x with symmetric Q.

    Pass a 2D tensor Q for a general quadratic, or a 0-dim tensor together with n
    for an n-by-n constant matrix Q = c * 11^T, i.e. F(x) = 0.5 * c * (sum_i x_i)^2.
    """

    def __init__(self, Q: Tensor, k: int, n: int | None = None, dtype: torch.dtype = torch.float64):
        if Q.dim() == 0:
            assert n is not None and n > 0, "n is required when Q is a scalar (constant matrix c * 11^T)"
            self._sum_x = None
        elif Q.dim() == 2 and Q.shape[0] == Q.shape[1]:
            assert n is None or n == Q.shape[0], "n must match Q.shape[0] when both are given"
            assert torch.equal(Q, Q.T), "Q must be symmetric"
            n = Q.shape[0]
        else:
            raise ValueError("Q must be a square matrix or a scalar tensor (constant c) with n set")
        super().__init__(k, n, dtype=dtype)
        self.Q = Q.to(dtype)

    def _eval_batch(self, x: Tensor) -> tuple[Tensor, int]:
        assert x.device == self.Q.device, "x and Q must be on the same device"
        if self.Q.dim() == 0:
            sum_x = x.sum(dim=1)
            Fvalues = 0.5 * self.Q * sum_x**2
        else:
            xq = x.to(dtype=self.Q.dtype) @ self.Q
            Fvalues = 0.5 * (x * xq).sum(dim=1)
        return Fvalues, 0

    def _set_state(self, x: Tensor, F_val: Tensor, *, sum_x: Tensor | None = None) -> None:
        """For scalar Q, pass sum_x to set _sum_x in O(1) when it is already known."""
        super()._set_state(x, F_val)
        if self.Q.dim() == 0:
            self._sum_x = sum_x if sum_x is not None else self.current_x.sum()


    # TODO: Cache Q @ current_x for matrix Q if many add/remove queries precede each
    # accepted move (e.g. neighbor search); update the cache by weight * Q[:, i]
    # when a move is accepted. This is not currently needed, since add of this function
    # is currently only used chain evaluations.
    def add(self, i: int, weight: Tensor) -> tuple[Tensor, Tensor, int]:
        assert weight.device == self.Q.device == self.current_x.device, "weight, current_x and Q must be on the same device"
        new_x = self.current_x.clone()
        new_x[i] += weight
        self._assert_in_Vn(new_x[i])
        if self.Q.dim() == 0:
            assert self._sum_x is not None
            new_sum = self._sum_x + weight
            new_val = 0.5 * self.Q * new_sum**2
        else:
            # Combine the marginal terms first so a zero change preserves the current value.
            marginal = weight * (self.Q[i, :] * self.current_x).sum() + 0.5 * weight**2 * self.Q[i, i]
            new_val = self.current_val + marginal
        return new_val, new_x, 0

    # new_sum already computed in add/remove, so it's a bit inefficient to recompute it in add_update/remove_update,
    # but want to keep return of add/remove consistent with base class.
    # TODO: if we refactor SequentialLatticeFunction to maintain a state object this can be avoided
    def add_update(self, i: int, weight: Tensor) -> tuple[Tensor, Tensor, int]:
        new_val, new_x, flops = self.add(i, weight)
        new_sum = self._sum_x + weight if self.Q.dim() == 0 else None
        self._set_state(new_x, new_val, sum_x=new_sum)
        return new_val, new_x, flops


class EmbeddingQuadraticLatticeFn(QuadraticLatticeFn):
    r"""Lattice function F(x) = 0.5 * p_x^T Q p_x with symmetric Q.
    and p_x = embedding_projections[x] if normalize is False.
    Otherwise, F(x) = 0.5 * (p_x - p_0)^T Q (p_x - p_0).
    Normalizing this way instead of simply subtracting F(0) to make F(x) non-increasing in x
    so a bound on the Lipschitz constant of its Lovasz extension can be easily computed as -F((k-1) 1_n)
    """
    def __init__(
        self,
        Q: Tensor,
        embedding_projections: Tensor,
        k: int,
        n: int | None = None,
        normalize: bool = True,
        dtype: torch.dtype = torch.float64,
    ):
        assert embedding_projections.shape == (k,), "embedding_projections must have shape (k,)"
        assert Q.device == embedding_projections.device, "Q and embedding_projections must be on the same device"
        if Q.dim() == 0:
            assert n is not None and n > 0, "n is required when Q is a scalar (constant matrix c * 11^T)"
            Q = Q * torch.ones((n, n), dtype=Q.dtype, device=Q.device)
        super().__init__(Q, k, n, dtype=dtype)
        self.embedding_projections = embedding_projections.to(dtype)
        zero_x = torch.zeros(1, self.n, dtype=torch.long, device=self.Q.device)
        self.p_0 = self._projections(zero_x) if normalize else zero_x
        # if normalize:
        #     self.F_0, _ = super()._eval_batch(self._projections(zero_x))
        # else:
        #     self.F_0 = torch.zeros(1, device=self.Q.device)

    def _projections(self, x: Tensor) -> Tensor:
        return self.embedding_projections[x]

    def _eval_batch(self, x: Tensor) -> tuple[Tensor, int]:
        return super()._eval_batch(self._projections(x) - self.p_0)
        # Fvalues, flops = super()._eval_batch(self._projections(x))
        # return Fvalues - self.F_0, flops

    def add(self, i: int, weight: Tensor) -> tuple[Tensor, Tensor, int]:
        assert weight.device == self.Q.device == self.current_x.device, "weight, current_x and Q must be on the same device"
        new_x = self.current_x.clone()
        new_x[i] += weight
        self._assert_in_Vn(new_x[i])
        delta_p = self.embedding_projections[new_x[i]] - self.embedding_projections[self.current_x[i]]
        current_p = self._projections(self.current_x)
        marginal = delta_p * (self.Q[i, :] * (current_p - self.p_0)).sum() + 0.5 * delta_p**2 * self.Q[i, i]
        return self.current_val + marginal, new_x, 0



class ModularLatticeFn(SequentialLatticeFunction): # TODO: not used anywhere yet, remove if not needed
    """Modular lattice function F(x) = w^T x."""

    def __init__(self, w: Tensor, k: int, dtype: torch.dtype = torch.float64):
        super().__init__(k, w.shape[0], dtype=dtype)
        self.w = w.to(dtype)

    def _eval_batch(self, x: Tensor) -> tuple[Tensor, int]:
        assert x.device == self.w.device, "x and w must be on the same device"
        return (x * self.w).sum(dim=1), 0

    def add(self, i: int, weight: Tensor) -> tuple[Tensor, Tensor, int]:
        assert weight.device == self.w.device == self.current_x.device, "weight, current_x and w must be on the same device"
        new_x = self.current_x.clone()
        new_x[i] += weight
        self._assert_in_Vn(new_x[i])
        new_val = self.current_val + weight * self.w[i]
        return new_val, new_x, 0


def latticefn_dr_submodular_decomp(
    F: LatticeFunction,
    hessian_upperbd: Tensor,
    embedding_projections: Tensor | None = None,
) -> tuple[LatticeFunction, LatticeFunction]:
    r"""Decompose a lattice function F: V^n -> R into the difference of two DR-submodular lattice functions G and H:

    F = G - H, with G = F + H and
    if embedding_projections is not None:
        H(x) = 0.5 * (p_x - p_0)^T Q (p_x - p_0), where p_x = embedding_projections[x],
    otherwise:
        H(x) = 0.5 * x^T Q x
    where Q = -max(hessian_upperbd, 0) if hessian_upperbd is a matrix or Q = -max(hessian_upperbd, 0) * 11^T if it is a scalar,
    and
        ((F(x + a_1 e_i1 + a_2 e_i2) - F(x + a_2 e_i2)) - (F(x + a_1 e_i1) - F(x))) <=  a_1 a_2 hessian_upperbd[i1, i2] (this is -alpha^unit_{i_1, i_2} in notes)
    
    Both G and H inherit F.dtype. 
    """
    if hessian_upperbd.max().item() <= 0: # DCA reduces to its submodular minimization inner solver in this case
        logging.info("hessian_upperbd <= 0 implies F is already DR-submodular, returning F as G and zero lattice function as H")
        H = make_zero_lattice_fn(F.k, F.n, dtype=F.dtype)
        return F, H

    alpha = -torch.clamp(hessian_upperbd, min=0)
    if embedding_projections is None:
        H = QuadraticLatticeFn(alpha, F.k, F.n, dtype=F.dtype)
    else:
        H = EmbeddingQuadraticLatticeFn(alpha, embedding_projections, F.k, F.n, dtype=F.dtype)
    G = LinearCombinationLatticeFn([F, H], [1.0, 1.0])
    return G, H
