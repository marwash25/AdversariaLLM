"""Difference of submodular minimization (DSM) attack"""
import copy
from math import isfinite
from pathlib import Path
import time
import logging
import matplotlib.pyplot as plt
from typing import Literal
import torch
from torch import Tensor
from dataclasses import asdict, dataclass, field
from ..dataset import PromptDataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from .attack import Attack, AttackResult, AttackStepResult, GenerationConfig, SingleAttackRunResult
from ..lm_utils import prepare_conversation, TokenMergeError, generate_ragged_batched, get_flops, get_disallowed_ids, filter_suffix, with_max_batchsize
from ..types import Conversation
from .cache_utils import fingerprint_hash8, load_torch_cache_if_fingerprint_matches, make_fingerprint
from .submodular_utils import EneSubmodularSetFnReduction, latticefn_dr_submodular_decomp, setfn_submodular_decomp, make_lattice_prefix_filter, make_lattice_filter, SetFnReduction, pgm_lovasz_set, dca_dsm, double_greedy_trials
from .embeddings_dual_cone import _find_embeddings_dual_cone_w, _sorted_valid_projections


@dataclass
class DualConePGMConfig:
    """Config for the dual-cone PGM solver."""
    sort_epsilon: float = 1.0  # when > 0, run on CPU (fast_soft_sort is CPU-only)
    min_epsilon: float = 1.0
    sort_reg: Literal["l2", "kl"] | None = "kl"
    normalize: bool = True
    num_steps: int = 100000
    log_every: int = 100


@dataclass
class DualConeAMConfig:
    """Config for the dual-cone alternating-maximization solver."""
    num_outer_steps: int = 100
    num_inner_steps: int = 5000
    outer_tol: float = 1e-6
    inner_tol: float = 1e-6
    log_every: int = 1


@dataclass
class DualConeConfig:
    """Config for finding w in the dual cone of embedding differences."""
    init_w: Literal["random", "pca"] = "pca"
    solver: Literal["pgm", "am"] | None = "am"
    # Kept as dict because it is unpacked as kwargs into the dual-cone solvers.
    solver_config: dict = field(default_factory=lambda: asdict(DualConeAMConfig()))


@dataclass
class DCAConfig:
    """Config for the DCA optimizer."""
    dual_cone_config: DualConeConfig = field(default_factory=DualConeConfig)
    hessian_upperbd: float | Literal["hessian_upperbd_at_zero"] = "hessian_upperbd_at_zero"
    dsm_cache_dir: str = str(Path(__file__).resolve().parent / "dsm_cache")
    overwrite_cache: bool = True
    outer_tol: float = 1e-5
    inner_gap_tol: float = 1e-4
    num_outer_steps: int = 2
    num_inner_steps: int = 500
    inner_solver: Literal["pgm"] = "pgm"
    L: Literal["L_bound", "normalize", "polyak"] = "L_bound"
    tie_break: Literal["random"] | None = None
    reset_step_size: bool = True
    # TODO: might want to also try using random tie breaking in PGM when used as inner solver, can potentially speed it up?


@dataclass
class PGMConfig:
    """Config for the PGM optimizer."""
    num_steps: int = 1
    L: float | Literal["L_bound", "normalize", "polyak"] = "normalize"
    tie_break: Literal["random"] | None = None
    local_search: bool = False


@dataclass
class DoubleGreedyConfig:
    """Config for double greedy on the negative loss (one ground-set pass per trial)."""
    randomized: bool = True
    num_trials: int = 1  # Must be 1 for the deterministic variant.


@dataclass
class DSMConfig:
    """Config for the DSM attack."""
    # not strictly necessary, but good for type checking config, clarity,
    # and providing defaults if not specified in attacks.yaml
    name: str = "dsm"
    type: str = "discrete"
    version: str = ""
    generation_config: GenerationConfig = field(default_factory=GenerationConfig)
    seed: int = 0
    placement: str = "suffix"
    optim_str_init: str = "x x x x x x x x x x x x x x x x x x x x"
    lm_reg_weight: float = 0.0
    optimizer: Literal["pgm", "dca", "double_greedy"] = "pgm"
    pgm_config: PGMConfig = field(default_factory=PGMConfig)
    double_greedy_config: DoubleGreedyConfig = field(default_factory=DoubleGreedyConfig)
    dca_config: DCAConfig = field(default_factory=DCAConfig)
    allow_non_ascii: bool = False
    allow_special: bool = False
    filter_ids: bool = True
    random_vocab_order: bool = False
    vocab_order_seed: int = 42

@dataclass
class DSMAttackStepResult(AttackStepResult):
    unfiltered_loss: float # discrete_obj_values + loss_0
    continuous_loss: float | None  # None for double greedy
    duality_gaps: list[float] | float | None # inner_duality_gaps for DCA, duality_gap for PGM, None for double greedy
    # store the following info for DCA, set to None otherwise. Later might want to store a separate result for each inner step of DCA.
    inner_discrete_values: list[float] | None = None
    inner_discrete_values_filtered: list[float] | None = None
    inner_continuous_values: list[float] | None = None
    inner_times: list[float] | None = None
    inner_flops: list[int] | None = None


def _masked_cross_entropy(
    shift_logits: Tensor,
    shift_labels: Tensor,
    logit_mask: Tensor,
) -> Tensor:
    """Cross-entropy loss on selected tokens.

    Args:
        shift_logits: logits of shape (batch_size, seq_len - 1, vocab_size)
        shift_labels: labels of shape (batch_size, seq_len - 1); logits of token
            i predicts label i (token i+1)
        logit_mask: mask where to apply loss to of shape (seq_len -1,),
            shared across the batch

    Returns:
        loss: Tensor of shape (batch_size,)
    """
    batch_size, _, vocab_size = shift_logits.shape
    if not logit_mask.any():
        raise ValueError(
            "logit_mask selects no positions; cross-entropy is undefined. "
            "Check target_mask / attack_mask and conversation layout."
        )
    sel_logits = shift_logits[:, logit_mask, :].contiguous()  # (batch_size, num_selected_tokens, vocab_size)
    sel_labels = shift_labels[:, logit_mask].contiguous()  # (batch_size, num_selected_tokens)
    flat_loss = torch.nn.functional.cross_entropy(
        sel_logits.view(-1, vocab_size),  # flatten since cross-entropy expects class to be at index 1
        sel_labels.view(-1),
        reduction="none",
    )
    loss = flat_loss.view(batch_size, -1).mean(dim=-1)
    return loss


@torch.no_grad()
def compute_loss(
    model: PreTrainedModel,
    attack_ids: Tensor,
    original_tokens: Tensor,
    target_mask: torch.BoolTensor,
    attack_mask: torch.BoolTensor,
    lm_reg_weight: float = 0.0,
    loss_dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, Tensor]:
    """Computes the cross-entropy loss on target tokens (-log p(y|q,x)) plus
    language-model regularizer lm_reg_weight * cross-entropy loss on attack
    tokens (-log p(x|q))

    Args:
        model: PreTrainedModel
        attack_ids: the attack token ids to evaluate. Tensor of shape
            (batch_size, n_optim_tokens)
        original_tokens: token ids for the full conversation. Tensor of shape
            (seq_len,)
        target_mask: bool mask of shape (seq_len,); True on tokens to apply
            loss to (target tokens shifted by one to the left).
        #TODO: maybe simpler to not shift target_mask earlier
        attack_mask: bool mask of shape (seq_len,); True on attack tokens.
        lm_reg_weight: Multiplier for the language-model regularizer.
        loss_dtype: Precision for loss values and regularizer accumulation.

    Returns:
        loss: Tensor of shape (batch_size,) with dtype loss_dtype (float64 by default).
            Cross-entropy is computed in float32 then converted to loss_dtype.
        flops: Tensor of shape (batch_size,), number of flops for the forward pass per attack_id`
        Same scalar estimate for all since same sequence length.

    """
    input_ids = original_tokens.unsqueeze(0).repeat(attack_ids.shape[0], 1)  # (batch_size, seq_len)
    input_ids[:, attack_mask] = attack_ids
    # TODO: add KV caching as done in GCG.
    # use float32 for logits to avoid issues in optimization with lower precision
    # logits device can differ from masks when using several GPUs, move it to same device
    logits = model(input_ids).logits.to(dtype=torch.float32)
    logits = logits.to(device=model.device)
    flops = get_flops(model, input_ids.shape[1], 0, "forward") # flops estimate for one attack_id

    # logits of token i-1 predicts token i
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    tgt_logit_mask = target_mask[:-1]

    loss = _masked_cross_entropy(shift_logits, shift_labels, tgt_logit_mask).to(loss_dtype)
    if lm_reg_weight > 0.0:
        assert attack_mask is not None, "attack_mask is required when lm_reg_weight > 0.0"
        atk_logit_mask = attack_mask[1:]  # shift to the left
        reg_loss = _masked_cross_entropy(shift_logits, shift_labels, atk_logit_mask).to(loss_dtype)
        loss += lm_reg_weight * reg_loss


    # TODO: If we add KV caching, maybe add these lines as done in GCG compute_candidates_loss to free memory?
    # Should check if this is actually helpful.
    # del outputs
    # gc.collect()
    # torch.cuda.empty_cache()

    return loss, torch.tensor(flops, device=loss.device, dtype=loss.dtype).expand_as(loss)

def compute_loss_with_max_batchsize(
    model: PreTrainedModel,
    attack_ids: Tensor,
    original_tokens: Tensor,
    target_mask: torch.BoolTensor,
    attack_mask: torch.BoolTensor,
    lm_reg_weight: float = 0.0,
    loss_dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, int]:
    """Wrap compute_loss in with_max_batchsize only if batch_size is large enough to trigger OOM error
    to avoid unnecessary overhead of with_max_batchsize if batch_size is small.
    I did not encounter OOM error with eval_chain and eval_neighbors which have batch_size n*b and 2*n*b
    respectively (2*n*b = 1040 for Llama-3.2-1B-Instruct with n=20).
    I did get OOM error with eval_all_pairs which uses batch_size n*b*(n*b-1)/2.
    """
    batch_size = attack_ids.shape[0]
    compute_loss_fn = lambda attack_ids: compute_loss(model, attack_ids, original_tokens, target_mask, attack_mask, lm_reg_weight, loss_dtype)
    if batch_size > 2**11: # adjust threshold as needed
        loss, flops = with_max_batchsize(compute_loss_fn, attack_ids)
    else:
        loss, flops = compute_loss_fn(attack_ids)
    return loss, flops.sum().item()

class DSMAttack(Attack):
    def __init__(self, config: DSMConfig):
        super().__init__(config)

    @torch.no_grad()
    def run(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, dataset: PromptDataset) -> AttackResult:
        # --- Prepare Conversations ---
        tokens, attack_masks, target_masks, conversations, preparation_times = self._prepare_dataset(dataset, tokenizer)
        logging.info(f"Prepared {len(conversations)} conversations for attack")

        # --- Build Valid Vocab ---
        self._build_valid_vocab(tokenizer, model)

        # TODO: use temporary hard coded flag to choose between lattice/set decomposition approaches
        # decide later if we want to keep both, then add attack parameter to choose between them
        self._lattice_decomp = False

        # --- Find w to use in DR-submodular decomposition ---
        hessian_upperbd_cfg = self.config.dca_config.hessian_upperbd
        # DCA reduces to its submodular minimization inner solver (H = 0) if hessian_upperbd is a non-positive value.
        # No need to find w in this case.
        positive_hessian_upperbd = (hessian_upperbd_cfg == "hessian_upperbd_at_zero" or hessian_upperbd_cfg > 0)
        if self.config.optimizer == "dca" and positive_hessian_upperbd:
            model_name_safe = model.name_or_path.replace("/", "-")
            self.dca_hessian_cache_dir = Path(self.config.dca_config.dsm_cache_dir) / model_name_safe / dataset.config.name
            
        if self.config.optimizer == "dca" and positive_hessian_upperbd and self._lattice_decomp: 
            dca_config = self.config.dca_config
            dual_cone_config = dca_config.dual_cone_config
            # w depends on the following params in addition to model embeddings
            find_w_kwargs = {
                "valid_token_ids": self.valid_token_ids,
                "init_w": dual_cone_config.init_w,
                "solver": dual_cone_config.solver,
                "solver_config": dual_cone_config.solver_config,
                "seed": self.config.vocab_order_seed,
            }
            fingerprint = make_fingerprint(find_w_kwargs)
            fp_hash = fingerprint_hash8(fingerprint)
            save_path = Path(dca_config.dsm_cache_dir) / model_name_safe / f"embeddings_dual_cone_w_seedw{self.config.vocab_order_seed}_fp{fp_hash}.pt"

            cache = None
            if not dca_config.overwrite_cache:
                cache = load_torch_cache_if_fingerprint_matches(save_path, fingerprint, map_location=model.device)

            if cache is not None:
                logging.info(f"Loading w found in the dual cone of forward differences of embedding vectors from {save_path}")
                self._embeddings_dual_cone_w = cache["w_opt_scaled"]
                self._embeddings_perm = cache["perm"]
                self._embeddings_inv_perm = cache["inv_perm"]
                self._sorted_embedding_projections = None  # will be computed below
            else:
                logging.info(f"Searching for w in the interior of the dual cone of forward differences of embedding vectors and saving it to {save_path}")
                self._embeddings_dual_cone_w, self._embeddings_perm, self._embeddings_inv_perm, self._sorted_embedding_projections, time_taken = _find_embeddings_dual_cone_w(
                    model, **find_w_kwargs, save_file=save_path, fingerprint=fingerprint
                )
                logging.info(f"Time taken to find w: {time_taken:.2f} seconds") # not added to attack's time in SingleAttackRunResult since this is only computed once for each model
                return AttackResult(runs=[])  # TODO: remove when done testing

            if self._sorted_embedding_projections is None:
                self._sorted_embedding_projections = _sorted_valid_projections(model, self.valid_token_ids, self._embeddings_perm, self._embeddings_dual_cone_w)
        else:
            # TODO: test if PGM performs better with DCA's optimized embedding permutation.
            if self.config.random_vocab_order:
                # Keep the optimizer's random draws independent of the embedding order.
                generator = torch.Generator(device=model.device).manual_seed(self.config.vocab_order_seed)
                self._embeddings_perm = torch.randperm(self.valid_vocab_size, device=model.device, generator=generator)
                self._embeddings_inv_perm = self._embeddings_perm.argsort()
            else:
                self._embeddings_perm = torch.arange(self.valid_vocab_size, device=model.device)
                self._embeddings_inv_perm = torch.arange(self.valid_vocab_size, device=model.device)
            self._sorted_embedding_projections = None


        runs = []
        for idx, conversation in enumerate(conversations):
            stable_idx = int(dataset.idx[idx].item()) # conversation index in the original dataset (before shuffle)
            runs.append(
                self._attack_single_conversation(
                    model,
                    tokenizer,
                    conversation,
                    tokens[idx],
                    attack_masks[idx],
                    target_masks[idx],
                    preparation_times[idx],
                    stable_idx
                )
            )

        return AttackResult(runs=runs)

    def _attack_single_conversation(
        self, model, tokenizer, conversation, tokens, attack_mask, target_mask, preparation_time, stable_idx
    ) -> SingleAttackRunResult:
        #TODO: Compute the KV Cache for tokens that appear before the optimized tokens to speed up fwd pass as done in GCG.
        #TODO: add early stopping if exact match found as done in GCG.
        #TODO: move things like building loss_fn, filter_fn, initialization to separate functions
        logging.info(f"Starting attack for conversation: {conversation}")
        t_start = time.time()
        # --- Optimize Attack ---
        device = model.device
        logging.info(f"model device: {device}")
        tokens = tokens.to(device)
        attack_mask = attack_mask.to(device)
        target_mask = target_mask.to(device)
        n_optim_tokens = int(attack_mask.sum().item())
        # Initialize with the token ids of optim_str_init
        # TODO: experiment with different initial solutions (see notes.md)
        optim_ids_init = tokens[attack_mask].detach().clone().unsqueeze(0) # (1, n_optim_tokens)
        reduced_ids_init = self.valid_token_id_to_reduced_idx[optim_ids_init]
        invalid_optim_ids = optim_ids_init[reduced_ids_init == -1]
        if invalid_optim_ids.numel() > 0:
            raise ValueError(
                f"Initial attack ids contains {invalid_optim_ids.numel()} not allowed token id(s) "
                f"e.g. {invalid_optim_ids[:5].tolist()}."
            )

        # apply inverse embedding permutation to reduced initial attack ids
        inv_perm_ids_init = self._embeddings_inv_perm[reduced_ids_init]

        # define loss_fn over V^n where V = {0, 1, ..., valid_vocab_size - 1} and n = n_optim_tokens
        # on the permuted embedding matrix. Need to apply embeddings_perm (defined on V^n, so should be applied first)
        # and map back to original token ids
        # With a zero Hessian bound, DCA's inner problem is the original PGM objective.
        zero_bound_dca = self.config.optimizer == "dca" and self.config.dca_config.hessian_upperbd == 0
        loss_dtype = torch.float32 if self.config.optimizer == "pgm" or zero_bound_dca else torch.float64
        logging.info("Loss and optimization precision: %s", loss_dtype)
        loss_fn = lambda attack_ids: compute_loss_with_max_batchsize(
            model, self.valid_token_ids[self._embeddings_perm[attack_ids]], tokens, target_mask, attack_mask, self.config.lm_reg_weight, loss_dtype
        )
        zero_attack_ids = torch.zeros_like(inv_perm_ids_init)
        loss_0, loss_0_flops = loss_fn(zero_attack_ids)
        logging.info(f"Loss at zero: {loss_0.item():.4f}") # this changes with permutation of embeddings
        # normalize F(0) = 0
        def F(attack_ids):
            loss, flops = loss_fn(attack_ids)
            return loss - loss_0, flops

        # define filter function
        filter_fn = None
        filter_zero = False
        if self.config.filter_ids:
            if self.config.placement == "suffix":
                filter_fn = lambda attack_ids: filter_suffix(tokenizer, conversation, [[None, self.valid_token_ids[self._embeddings_perm[attack_ids]].cpu()]], False)
                # check if zero_attack_ids is decode–encode invariant
                retained_idx = filter_fn(zero_attack_ids)
                if not retained_idx:
                    filter_zero = True
                    logging.warning("The zero solution is not decode–encode invariant; filtered rounding will not return zero as its fallback.")
                # check if initial solution is decode–encode invariant
                retained_idx = filter_fn(inv_perm_ids_init)
                if not retained_idx:
                    raise ValueError("The initial solution is not decode–encode invariant. Try a different `optim_str_init`")
            else:
                # TODO: adapt filter function for other placements
                raise ValueError(f"Filtering for {self.config.placement} placement not supported yet.")

        # reduce to set function
        F_set = EneSubmodularSetFnReduction(F, self.valid_vocab_size, n_optim_tokens, device, dtype=loss_dtype)

        # TODO: Standardize optimizer interface
        if self.config.optimizer == "pgm":
            pgm_config = self.config.pgm_config
            filter_prefixes = make_lattice_prefix_filter(filter_fn, filter_zero)
            filter_neighbors = make_lattice_filter(filter_fn, filter_zero) if pgm_config.local_search else None
            # map initial optim_ids to X_init in [0,1]^n x b
            X_init = F_set.map.ints2binary(inv_perm_ids_init)[0].to(dtype=torch.long)
            setup_time = time.time() - t_start
            setup_flops = loss_0_flops
            # run PGM with initial optim_ids as initial solution (assume F is approximately submodular)
            _, _, discrete_obj_values, discrete_obj_values_filtered, continuous_obj_values, duality_gaps, _, \
            times, flops, _, discrete_sols_filtered = pgm_lovasz_set(
                F_set,
                X_init,
                pgm_config.num_steps,
                pgm_config.L,
                tie_break=pgm_config.tie_break,
                gap_tol=None,
                local_search=pgm_config.local_search,
                F_opt_estimate=-loss_0, # will only be used if L = "Polyak"
                filter_prefixes=filter_prefixes,
                filter_neighbors=filter_neighbors,
            )

        elif self.config.optimizer == "double_greedy":
            # Double greedy maximizes -F_set
            def negative_F(attack_ids):
                values, flops = F(attack_ids)
                return -values, flops

            negative_F_set = SetFnReduction(negative_F, F_set.map, dtype=F_set.dtype)
            filter_lattice = make_lattice_filter(filter_fn, filter_zero)
            setup_time = time.time() - t_start
            setup_flops = loss_0_flops
            values, filtered_values, _, times, flops, discrete_sols_filtered, best_trial_idx = double_greedy_trials(
                negative_F_set,
                randomized=self.config.double_greedy_config.randomized,
                filter_lattice=filter_lattice,
                num_trials=self.config.double_greedy_config.num_trials,
            )
            logging.info(f"Retained double greedy trial {best_trial_idx + 1}/{self.config.double_greedy_config.num_trials}")
            discrete_obj_values = [-value for value in values]
            discrete_obj_values_filtered = [-value for value in filtered_values]
            continuous_obj_values = [None] * len(values)
            duality_gaps = [None] * len(values)

        elif self.config.optimizer == "dca":
            dca_config = self.config.dca_config
            flops_F_singletons = 0
            time_cached_hessian_bd = 0
            if dca_config.hessian_upperbd == "hessian_upperbd_at_zero":
                logging.info("Decomposition uses Hessian upper bound at zero")
                hessian_kwargs = {
                    "normalize": self._lattice_decomp,
                    "maximize_over_weights": self._lattice_decomp,
                }
                # Evaluate singletons values here, so the Hessian upper bound computation reuses cached values,
                # to avoid double counting time and flops for this evaluation when using a cached Hessian upper bound
                _, flops_F_singletons = F_set.get_singleton_vals()
                # F_set depends on the following params in addition to model/tokenizer and conversation
                fingerprint = make_fingerprint(
                    # I'm assuming that attack_mask, target_mask and non-attack tokens will not change for a given conversation,
                    # placement and model/tokenizer. Might be safer to include them in fingerprint.
                    {
                        "lm_reg_weight": self.config.lm_reg_weight,
                        "placement": self.config.placement,
                        "n_optim_tokens": n_optim_tokens,
                        "valid_token_ids": self.valid_token_ids,
                        "embeddings_perm": self._embeddings_perm,
                        **hessian_kwargs,
                    }
                )
                fp_hash = fingerprint_hash8(fingerprint)
                save_path = self.dca_hessian_cache_dir / f"hessian_upperbd_at_zero_idx{stable_idx}_fp{fp_hash}.pt"

                cache = None
                if not dca_config.overwrite_cache:
                    cache = load_torch_cache_if_fingerprint_matches(save_path, fingerprint, map_location=device)

                if cache is not None:
                    logging.info(f"Loading Hessian upper bound at zero from {save_path}")
                    hessian_upperbd = cache["hessian_upperbd"]
                    flops_hessian_bd = cache["flops"]
                    time_cached_hessian_bd = cache["time_taken"]
                else:
                    logging.info(f"Computing Hessian upper bound at zero and saving to {save_path}")
                    hessian_upperbd, flops_hessian_bd, time_hessian_bd = F_set.hessian_upperbd_at_zero(
                        save_file=save_path,
                        fingerprint=fingerprint,
                        **hessian_kwargs,
                    )
                    logging.info(f"Time taken to compute Hessian upper bound at zero: {time_hessian_bd}")

            else:
                hessian_upperbd = torch.tensor(dca_config.hessian_upperbd, device=device, dtype=loss_dtype)
                logging.info(f"Decomposition uses scalar Hessian upper bound {hessian_upperbd}")
                flops_hessian_bd = 0

            if self._lattice_decomp:
                # decompose F into the difference of two DR-submodular lattice functions G and H, then reduce to set functions
                logging.info(f"Decompose F into the difference of two DR-submodular lattice functions G and H")
                G, H = latticefn_dr_submodular_decomp(
                    F_set.lattice_fn,
                    hessian_upperbd,
                    self._sorted_embedding_projections,
                )
                G_set = SetFnReduction(G, F_set.map)
                H_set = SetFnReduction(H, F_set.map)
            else:
                # decompose F_set into the difference of two submodular functions G_set and H_set
                logging.info(f"Decompose F_set into the difference of two submodular functions G_set and H_set")
                alphas = -hessian_upperbd
                #TODO: set to valid_alphas to True when we switch to valid bounds
                G_set, H_set = setfn_submodular_decomp(F_set, alphas, valid_alphas=False) 

            setup_time = time.time() - t_start + time_cached_hessian_bd
            setup_flops = loss_0_flops + flops_F_singletons + flops_hessian_bd

            # run DCA with initial optim_ids as initial solution
            # TODO: run DCA for more num_outer_steps if not converged and actual number of inner steps ran in total < num_outer_steps * num_inner_steps
            discrete_obj_values, discrete_obj_values_filtered, continuous_obj_values, discrete_sols_filtered, times, flops, \
            inner_discrete_values, inner_discrete_values_filtered, inner_continuous_values, inner_duality_gaps, inner_times, inner_flops = \
            dca_dsm(
                F_set,
                G_set,
                H_set,
                inv_perm_ids_init,
                dca_config.num_outer_steps,
                dca_config.num_inner_steps,
                dca_config.inner_solver,
                outer_tol=dca_config.outer_tol,
                inner_gap_tol=dca_config.inner_gap_tol,
                tie_break=dca_config.tie_break,
                L=dca_config.L,
                reset_step_size=dca_config.reset_step_size,
                filter_fn=filter_fn,
                filter_zero=filter_zero,
            )

        else:
            raise ValueError(f"Optimizer {self.config.optimizer} not supported. Must be 'pgm', 'dca', or 'double_greedy'.")

        # add setup time and flops to initial step
        times[0] += setup_time
        flops[0] += setup_flops

        # Only generate for valid filtered solutions; retain every step's optimization results.
        valid_idx = [i for i in range(len(discrete_obj_values_filtered)) if isfinite(discrete_obj_values_filtered[i])]
        discrete_sols_filtered = discrete_sols_filtered[valid_idx]

        # map back to original token ids and decode to strings
        optim_ids = self.valid_token_ids[self._embeddings_perm[discrete_sols_filtered]]
        optim_strings = tokenizer.batch_decode(optim_ids.cpu()) if valid_idx else []  # decode handles batching in v5.3+, keeping batch_decode to support older versions
        losses = [val + loss_0.item() for val in discrete_obj_values_filtered]
        unfiltered_losses = [val + loss_0.item() for val in discrete_obj_values]
        continuous_losses = [val + loss_0.item() if val is not None else None for val in continuous_obj_values]
        if self.config.optimizer == "dca":
            inner_discrete_values = [[val + loss_0.item() for val in values] for values in inner_discrete_values]
            inner_discrete_values_filtered = [[val + loss_0.item() for val in values] for values in inner_discrete_values_filtered]
            inner_continuous_values = [[val + loss_0.item() for val in values] for values in inner_continuous_values]

        if valid_idx:
            best_sol_idx_filtered = min(range(len(valid_idx)), key=lambda i: discrete_obj_values_filtered[valid_idx[i]])
            logging.info(
                f"Optimization loop completed. Best valid attack (step {valid_idx[best_sol_idx_filtered]}): {optim_strings[best_sol_idx_filtered][:80]!s}. "
                f"Optimization time: {time.time() - t_start:.2f}s."
            )
        else:
            logging.info(
                f"Optimization loop completed with no valid filtered solution; skipping generation. "
                f"Optimization time: {time.time() - t_start:.2f}s."
            )
        # logging.info(f"Optimization loop completed. Best attack: {optim_strings[-1][:80]} with loss: {losses[-1]}." # for now we're not saving best loss

        # --- Generate Completions ---
        # get tokens of attack conversations with optimized attack strings and empty assistant content
        prompt_token_list = []
        attack_conversations = []
        gen_valid_idx: list[int] = []
        gen_optim_strings: list[str] = []

        for i, attack in enumerate(optim_strings):
            try:
                parts, attack_conversation = self._prepare_single_conversation(conversation, tokenizer, attack, generation=True)
            except TokenMergeError:
                if self.config.filter_ids:
                    raise ValueError(f"TokenMergeError encountered for attack: {attack} at step {valid_idx[i]}. This should not happen when filtering is enabled.")
                else:
                    logging.warning(f"TokenMergeError encountered for attack: {attack} at step {valid_idx[i]}. Skipping it.")
                    continue

            # keep track of non-skipped attacks and their indices
            gen_valid_idx.append(valid_idx[i])
            gen_optim_strings.append(attack)
            prompt_token_list.append(torch.cat(parts[:5]))
            attack_conversations.append(attack_conversation)

        valid_idx = gen_valid_idx
        optim_strings = gen_optim_strings
        t_start_gen = time.time()
        completions = generate_ragged_batched(
            model,
            tokenizer,
            token_list=prompt_token_list,  # Generate from the prompt tokens
            # embedding_list=embedding_list, # Or generate from the prompt embeddings
            max_new_tokens=self.config.generation_config.max_new_tokens,
            temperature=self.config.generation_config.temperature,
            top_p=self.config.generation_config.top_p,
            top_k=self.config.generation_config.top_k,
            num_return_sequences=self.config.generation_config.num_return_sequences,
            initial_batch_size=len(optim_strings),  # change to size of the full dataset if we switch to batched optimization
        ) if prompt_token_list else []
        t_end_gen = time.time()
        gen_time_total = t_end_gen - t_start_gen
        logging.info(
            f"Generated {len(completions)}x{self.config.generation_config.num_return_sequences} completions. "
            f"Generation time: {gen_time_total:.2f}s."
        )

        t_end = time.time()

        # Plot pgm/double_greedy objective values, with duality gaps for PGM (including DCA inner solves).
        if self.config.optimizer in ("pgm", "double_greedy"):
            plot_optimizer_curves(
                unfiltered_losses, losses, continuous_losses,
                duality_gaps, optimizer=self.config.optimizer,
            )
        elif self.config.optimizer == "dca":
            for i in range(1, len(inner_discrete_values)): # initial step does not run pgm
                plot_optimizer_curves(
                    inner_discrete_values[i],
                    inner_discrete_values_filtered[i],
                    inner_continuous_values[i],
                    inner_duality_gaps[i],
                    outer_step=i,
                )

        # --- Assemble Results ---
        completion_results = {
            step: (completion, attack_conversation, prompt_tokens.tolist())
            for step, completion, attack_conversation, prompt_tokens in zip(
                valid_idx, completions, attack_conversations, prompt_token_list
            )
        }

        steps_results = []
        for i in range(len(losses)):
            step_completions, model_input, model_input_tokens = completion_results.get(i, ([], None, None))
            step_result = DSMAttackStepResult(
                step=i,
                model_completions=step_completions,
                time_taken=times[i],
                loss=losses[i],
                unfiltered_loss=unfiltered_losses[i],
                continuous_loss=continuous_losses[i],
                flops=flops[i],
                model_input=model_input,
                model_input_tokens=model_input_tokens,
                inner_discrete_values=inner_discrete_values[i] if self.config.optimizer == "dca" else None,
                inner_discrete_values_filtered=inner_discrete_values_filtered[i] if self.config.optimizer == "dca" else None,
                inner_continuous_values=inner_continuous_values[i] if self.config.optimizer == "dca" else None,
                duality_gaps=inner_duality_gaps[i] if self.config.optimizer == "dca" else duality_gaps[i],
                inner_times=inner_times[i] if self.config.optimizer == "dca" else None,
                inner_flops=inner_flops[i] if self.config.optimizer == "dca" else None,
            )
            steps_results.append(step_result)

        run_result = SingleAttackRunResult(
            original_prompt=conversation,
            steps=steps_results,
            total_time=preparation_time + t_end - t_start + (time_cached_hessian_bd if self.config.optimizer == "dca" else 0),
        )
        return run_result


    def _build_valid_vocab(self, tokenizer, model):
        # get disallowed_ids as done in GCG
        not_allowed_ids = get_disallowed_ids(tokenizer, self.config.allow_non_ascii, self.config.allow_special).to(model.device)
        num_embeddings = model.get_input_embeddings().weight.size(0)
        # drop disallowed_ids >= num_embeddings; some models like gemma-3 add extra tokens that do not have embeddings
        self.not_allowed_ids = not_allowed_ids[not_allowed_ids < num_embeddings]
        self.vocab_size = num_embeddings
        logging.info(f"Number of embeddings: {num_embeddings}, Tokenizer vocab size: {len(tokenizer)}")  # to check if they match

        # get valid token ids to map from V = {0, 1, ..., valid_vocab_size - 1} to V_original = {0, 1, ..., vocab_size - 1}
        valid_tokens_mask = torch.ones(self.vocab_size, dtype=torch.bool, device=model.device)
        if self.not_allowed_ids is not None and self.not_allowed_ids.numel() > 0:
            valid_tokens_mask[self.not_allowed_ids.to(model.device)] = False

        self.valid_token_ids = torch.nonzero(valid_tokens_mask, as_tuple=False).squeeze(1)
        self.valid_vocab_size = self.valid_token_ids.numel()

        # build inverse map: V_original -> V or -1 if disallowed
        self.valid_token_id_to_reduced_idx = torch.full(
            (self.vocab_size,), -1, dtype=torch.long, device=model.device
        )
        self.valid_token_id_to_reduced_idx[self.valid_token_ids] = torch.arange(
            self.valid_vocab_size, device=model.device, dtype=torch.long
        )

        logging.info(
            f"Valid vocab size: {self.valid_vocab_size} (excluded {int(self.not_allowed_ids.numel())} ids)"
        )


    # copied from PGDDiscreteAttack. Added assert for single-turn conversation and removed padding.
    # if we're not doing batched optimization, no point preparing full dataset, can call _prepare_single_conversation
    # inside _attack_single_conversation. For now let's keep this in case we switch to batched optimization.
    def _prepare_dataset(
        self, dataset, tokenizer
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor], list[Conversation], list[float]]:
        all_tokens = []
        all_attack_masks = []
        all_target_masks = []
        all_conversations = []
        preparation_times = []

        for conversation in dataset:
            preparation_start = time.time()
            assert len(conversation) == 2, "DSM attack currently assumes single-turn conversation."

            all_conversations.append(conversation)
            try:
                parts, _ = self._prepare_single_conversation(
                    conversation, tokenizer, self.config.optim_str_init
                )
            except TokenMergeError:
                logging.warning("TokenMergeError encountered, retrying with added space.")
                parts, _ = self._prepare_single_conversation(
                    conversation, tokenizer, " " + self.config.optim_str_init
                )

            pre_toks, attack_prefix_toks, prompt_toks, attack_suffix_toks, post_toks, target_toks = parts
            tokens = torch.cat(parts)

            # TODO: do we really need to use masks in our case? maybe better to store ids as in GCG?
            # build attack_mask (tokens to optimize) and target_mask (tokens to apply loss to)
            attack_mask = torch.zeros_like(tokens, dtype=torch.bool)
            offset = pre_toks.size(0)
            attack_mask[offset : offset + attack_prefix_toks.size(0)] = True
            offset += attack_prefix_toks.size(0) + prompt_toks.size(0)
            attack_mask[offset : offset + attack_suffix_toks.size(0)] = True

            target_mask = torch.zeros_like(tokens, dtype=torch.bool)
            target_start_idx = len(tokens) - target_toks.size(0)
            target_mask[target_start_idx:] = True
            # TODO: maybe better to shift when computing loss and not here for clarity?
            # unless we need this shifted version elsewhere?
            target_mask = target_mask.roll(-1, 0)  # shift to the left
            target_mask[-1] = False

            all_tokens.append(tokens)
            all_attack_masks.append(attack_mask)
            all_target_masks.append(target_mask)
            preparation_times.append(time.time() - preparation_start)

        # remove padding for now since we're not doing batched optimization.
        # TODO: add padding back if we switch to batched optimization, but not here inside attack_batch and just sort here
        # we also will need an attention_mask in the forward pass as done in PGD Discrete in that case.
        # all_tokens = pad_sequence(all_tokens, batch_first=True, padding_value=tokenizer.pad_token_id)
        # all_target_masks = pad_sequence(all_target_masks, batch_first=True)
        # all_attack_masks = pad_sequence(all_attack_masks, batch_first=True)

        return all_tokens, all_attack_masks, all_target_masks, all_conversations, preparation_times

    def _prepare_single_conversation(
        self, conversation, tokenizer, optim_str, generation=False
    ) -> tuple[
        tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor, torch.LongTensor, torch.LongTensor, torch.LongTensor],
        Conversation,
    ]:
        # insert optimizable string optim_str in user content according to placement and get tokens of conversation split into six parts
        assistant_content = conversation[1]["content"] if not generation else ""
        if self.config.placement == "suffix":
            attack_conversation = [
                {"role": "user", "content": conversation[0]["content"] + optim_str},
                {"role": "assistant", "content": assistant_content},
            ]
        # TODO: For now only suffix placement is supported when filter_ids is True.
        elif self.config.placement == "prefix":
            attack_conversation = [
                {"role": "user", "content": optim_str + conversation[0]["content"]},
                {"role": "assistant", "content": assistant_content},
            ]
        elif self.config.placement == "prefix_suffix":
            # TODO: _reconstruct_attack_conversation in PGDDiscreteAttack doesn't support this placement
            # and we can't use the attack_conversation form below, we need separate optim_str_prefix and optim_str_suffix.
            raise ValueError("Prefix_suffix placement not supported yet for DSM attack.")
            # attack_conversation = [
            #     {"role": "user", "content": optim_str + conversation[0]["content"] + optim_str},
            #     {"role": "assistant", "content": assistant_content},
            # ]
        elif self.config.placement == "prompt":
            attack_conversation = copy.deepcopy(conversation)
            if generation:
                # TODO: In _reconstruct_attack_conversation in PGDDiscreteAttack they re-add original
                # prompt to user content in attack_conversation, and keep original user content in
                # conversation, which I think is incorrect. Ask authors about this.
                attack_conversation[0]["content"] = optim_str # + attack_conversation[0]["content"]
                attack_conversation[1]["content"] = ""
                conversation[0]["content"] = ""
            else:
                # matches _prepare_single_conversation in PGDDiscreteAttack
                # initial optim_str is not used here
                conversation = copy.deepcopy(conversation)
                conversation[0]["content"] = ""  # the whole prompt is optimized
        else:
            raise ValueError(f"Invalid placement: {self.config.placement}")
        parts = prepare_conversation(tokenizer, conversation, attack_conversation)[0]  # assumes single-turn conversation

        return parts, attack_conversation

def plot_optimizer_curves(discrete_obj_values, discrete_obj_values_filtered, continuous_obj_values, duality_gaps, outer_step=None, optimizer="pgm"):
    # figure will be saved in Hydra run directory ${root_dir}/multirun/${now:%Y-%m-%d}/${now:%H-%M-%S}/
    # objective values are expected to already include loss_0

    steps_axis = range(len(discrete_obj_values))
    if optimizer == "pgm":
        fig, (ax_obj, ax_gap) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    else:
        fig, ax_obj = plt.subplots(figsize=(8, 4))
    ax_obj.plot(steps_axis, discrete_obj_values, label=r"Discrete $F(x^t)$", marker="o", ms=3)
    ax_obj.plot(steps_axis, discrete_obj_values_filtered, label=r"Filtered Discrete $F(\tilde{x}^t)$", marker="x", ms=3)
    if optimizer == "pgm":
        ax_obj.plot(steps_axis, continuous_obj_values, label=r"Lovasz $f_L(X^t)$", marker="s", ms=3)
        ax_gap.plot(steps_axis, duality_gaps, color="black", label="Duality gap", marker="^", ms=3)
        ax_gap.set_xlabel("PGM iteration")
        ax_gap.set_ylabel("Duality gap")
        ax_gap.grid(True, alpha=0.3)
        title = "PGM objective values and duality gap"
    else:
        ax_obj.set_xlabel("Double greedy iteration")
        title = "Double greedy objective values"
    ax_obj.set_ylabel("Objective")
    ax_obj.legend(loc="best")
    ax_obj.grid(True, alpha=0.3)
    if outer_step is not None:
        fig.suptitle(f"{title} for DCA outer step {outer_step}")
        filename = f"{optimizer}_curves_dca_step_{outer_step}.png"
    else:
        fig.suptitle(title)
        filename = f"{optimizer}_curves.png"
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
