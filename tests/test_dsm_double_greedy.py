"""DSM double-greedy integration with a small, exactly solvable loss."""

from types import SimpleNamespace

import pytest
import torch

from llm_quick_check.attacks import dsm


@pytest.mark.parametrize("randomized,num_trials", [(False, 1), (True, 1), (True, 3)])
@pytest.mark.parametrize("filter_mode", ["disabled", "some_valid", "none_valid"])
def test_double_greedy_minimizes_loss_and_preserves_filtered_steps(monkeypatch, tmp_path, randomized, num_trials, filter_mode):
    monkeypatch.chdir(tmp_path)
    filter_ids = filter_mode != "disabled"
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
    generated_tokens = []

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
        assert token_list  # An entirely invalid run must skip the generation call.
        generated_tokens.extend(tokens.tolist() for tokens in token_list)
        return [["completion"] for _ in token_list]

    if filter_mode == "none_valid":
        double_greedy_trials = dsm.double_greedy_trials

        def reject_all_solutions(*args, **kwargs):
            values, _, sols, times, flops, filtered_ids, best_trial_idx = double_greedy_trials(*args, **kwargs)
            # Invalid solutions have no usable token IDs and must never be decoded.
            filtered_ids.fill_(1000)
            return values, [-float("inf")] * len(values), sols, times, flops, filtered_ids, best_trial_idx

        monkeypatch.setattr(dsm, "double_greedy_trials", reject_all_solutions)

    monkeypatch.setattr(dsm, "compute_loss_with_max_batchsize", loss)
    monkeypatch.setattr(dsm, "filter_suffix", filter_suffix)
    monkeypatch.setattr(dsm, "generate_ragged_batched", generate)
    monkeypatch.setattr(attack, "_prepare_single_conversation", prepare)
    tokenizer = SimpleNamespace(batch_decode=lambda ids: [str(row[0].item()) for row in ids])
    result = attack._attack_single_conversation(
        SimpleNamespace(device=torch.device("cpu")), tokenizer, conversation,
        torch.tensor([10]), torch.tensor([True]), torch.tensor([False]), 0., 0,
    )

    assert [step.step for step in result.steps] == [0, 1, 2]
    expected_losses = {
        "disabled": [6., 5., 5.],
        "some_valid": [float("inf"), 5., 5.],
        "none_valid": [float("inf")] * 3,
    }
    assert [step.loss for step in result.steps] == expected_losses[filter_mode]
    assert [step.unfiltered_loss for step in result.steps] == [6., 5., 5.]
    assert len(generated_tokens) == {"disabled": 3, "some_valid": 2, "none_valid": 0}[filter_mode]
    assert (tmp_path / "double_greedy_curves.png").is_file()
    assert result.total_time >= 0
    assert len(evaluated_flops) == 1 + 3 * num_trials  # Baseline plus three batches per trial.
    for step in result.steps:
        assert step.continuous_loss is None
        assert step.duality_gaps is None
        assert step.inner_discrete_values is None
        assert step.time_taken >= 0
        if step.loss == float("inf"):
            assert step.model_completions == []
            assert step.model_input is None
            assert step.model_input_tokens is None
        else:
            assert step.model_completions == ["completion"]
            assert step.model_input == conversation
            assert step.model_input_tokens == generated_tokens.pop(0)
    # All trials tie here, so retain the first trial's costs plus the baseline.
    assert sum(step.flops for step in result.steps) == sum(evaluated_flops[:4])
