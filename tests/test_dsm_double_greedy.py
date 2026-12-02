"""DSM double-greedy integration with a small, exactly solvable loss."""

from types import SimpleNamespace

import pytest
import torch

from llm_quick_check.attacks import dsm


@pytest.mark.parametrize("randomized,num_trials", [(False, 1), (True, 1), (True, 3)])
@pytest.mark.parametrize("filter_ids", [False, True])
def test_double_greedy_minimizes_loss_and_preserves_filtered_steps(monkeypatch, randomized, num_trials, filter_ids):
    attack = dsm.DSMAttack(dsm.DSMConfig(
        optimizer="double_greedy",
        double_greedy_config=dsm.DoubleGreedyConfig(randomized=randomized, num_trials=num_trials),
        filter_ids=filter_ids,
        pgm_config=dsm.PGMConfig(num_steps=0),  # Does not limit double greedy's pass.
    ))
    attack.valid_token_ids = torch.tensor([10, 20, 30])
    attack.valid_vocab_size = 3
    attack.valid_token_id_to_reduced_idx = torch.full((31,), -1)
    attack.valid_token_id_to_reduced_idx[attack.valid_token_ids] = torch.arange(3)
    attack._embeddings_perm = torch.tensor([2, 0, 1])
    attack._embeddings_inv_perm = attack._embeddings_perm.argsort()
    conversation = [{"role": "user", "content": "test"}]
    evaluated_flops = []

    def loss(model, ids, *args):
        # In permuted coordinates this is (x - 1)^2 + 5, minimized at token 10.
        values = (ids[:, 0] != 10).double() + 5.
        evaluated_flops.append(7 * len(ids))
        return values, evaluated_flops[-1]

    def filter_suffix(tokenizer, conversation, suffixes, *args):
        ids = suffixes[0][1]
        return (ids[:, 0] == 10).nonzero().flatten().tolist()

    def prepare(conversation, tokenizer, attack_string, generation):
        return [torch.tensor([int(attack_string)])], conversation

    def generate(*args, token_list, **kwargs):
        return [["completion"] for _ in token_list]

    monkeypatch.setattr(dsm, "compute_loss_with_max_batchsize", loss)
    monkeypatch.setattr(dsm, "filter_suffix", filter_suffix)
    monkeypatch.setattr(dsm, "generate_ragged_batched", generate)
    monkeypatch.setattr(attack, "_prepare_single_conversation", prepare)
    tokenizer = SimpleNamespace(batch_decode=lambda ids: [str(row[0].item()) for row in ids])
    result = attack._attack_single_conversation(
        SimpleNamespace(device=torch.device("cpu")), tokenizer, conversation,
        torch.tensor([10]), torch.tensor([True]), torch.tensor([False]), 0., 0,
    )

    assert [step.step for step in result.steps] == ([1, 2] if filter_ids else [0, 1, 2])
    assert [step.loss for step in result.steps] == ([5., 5.] if filter_ids else [6., 5., 5.])
    assert result.steps[-1].model_input_tokens == [10]
    assert len(evaluated_flops) == 1 + 3 * num_trials  # Baseline plus three batches per trial.
    for step in result.steps:
        assert step.unfiltered_loss == step.loss
        assert step.continuous_loss is None
        assert step.duality_gaps is None
        assert step.inner_discrete_values is None
        assert step.time_taken >= 0
        assert step.model_completions == ["completion"]
    if not filter_ids:
        # All trials tie here, so retain the first trial's costs plus the baseline.
        assert sum(step.flops for step in result.steps) == sum(evaluated_flops[:4])
