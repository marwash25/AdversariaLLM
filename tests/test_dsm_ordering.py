from types import SimpleNamespace

import torch

from llm_quick_check.attacks import dsm
from llm_quick_check.attacks.embeddings_dual_cone import _find_embeddings_dual_cone_w


def test_embedding_ordering(monkeypatch):
    embeddings = torch.nn.Embedding(10, 1)
    model = SimpleNamespace(device=embeddings.weight.device, get_input_embeddings=lambda: embeddings)
    monkeypatch.setattr(dsm, "get_disallowed_ids", lambda *args: torch.tensor([1, 4]))

    def ordering(**kwargs):
        attack = dsm.DSMAttack(dsm.DSMConfig(**kwargs))
        rng_state = torch.get_rng_state()
        attack.run(model, tokenizer=range(10), dataset=[])
        assert torch.equal(torch.get_rng_state(), rng_state)
        return attack._embeddings_perm, attack._embeddings_inv_perm

    identity = torch.arange(8)
    perm, inv_perm = ordering()
    assert torch.equal(perm, identity)
    assert torch.equal(inv_perm, identity)

    perm, inv_perm = ordering(random_vocab_order=True)
    assert not torch.equal(perm, identity)
    assert torch.equal(perm[inv_perm], identity)
    assert torch.equal(perm, ordering(random_vocab_order=True, seed=1, vocab_order_seed=42)[0])
    assert not torch.equal(perm, ordering(random_vocab_order=True, vocab_order_seed=43)[0])


def test_random_dual_cone_initialization_preserves_rng_state():
    embeddings = torch.nn.Embedding.from_pretrained(torch.eye(8))
    model = SimpleNamespace(device=embeddings.weight.device, get_input_embeddings=lambda: embeddings)
    ids = torch.arange(8)

    def direction(seed):
        rng_state = torch.get_rng_state()
        w, perm, inv_perm, _, _ = _find_embeddings_dual_cone_w(model, ids, init_w="random", seed=seed)
        assert torch.equal(torch.get_rng_state(), rng_state)
        assert torch.equal(perm, w.argsort())  # The embedding matrix is the identity.
        assert torch.equal(perm[inv_perm], ids)
        return w

    w = direction(42)
    assert torch.equal(w, direction(42))
    assert not torch.equal(w, direction(43))
