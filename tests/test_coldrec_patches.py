"""Regression tests for the P29 patches to third_party/ColdRec (branch p29-patches)."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

COLDREC = os.path.join(os.path.dirname(__file__), "..", "third_party", "ColdRec")
sys.path.insert(0, os.path.abspath(COLDREC))

from model.MF import MF  # noqa: E402
from model.KNN import _exact_ip_topk  # noqa: E402


def _args(**kw):
    base = dict(topN="10,20", model="MF", dataset="toy", emb_size=8, epochs=1, bs=4, lr=0.1,
                reg=0.0, early_stop=10, eval_every=1, cold_object="item", backbone="MF",
                valid_type="all", save_emb=False)
    base.update(kw)
    return SimpleNamespace(**base)


def _config(args):
    data = SimpleNamespace(user_num=5, item_num=7)
    return SimpleNamespace(args=args, data=data, device=torch.device("cpu"))


def test_patch1_mf_best_checkpoint_is_a_snapshot():
    """Upstream save() kept references to the live Parameters, so 'best' tracked the last epoch."""
    trainer = MF(_config(_args()))
    trainer.save()
    snapshot = trainer.best_user_emb.clone()
    opt = torch.optim.SGD(trainer.model.parameters(), lr=1.0)
    user_emb, item_emb = trainer.model()
    (user_emb.sum() + item_emb.sum()).backward()
    opt.step()
    assert not torch.equal(trainer.model()[0], snapshot), "sanity: parameters did change"
    assert torch.equal(trainer.best_user_emb, snapshot), "best checkpoint must not follow later updates"


def test_patch2_dropoutnet_backbone_frozen(tmp_path, monkeypatch):
    from model.DropoutNet import DropoutNet_Learner
    monkeypatch.chdir(tmp_path)
    os.makedirs("emb")
    torch.save(torch.randn(5, 8), "emb/toy_cold_item_MF_user_emb.pt")
    torch.save(torch.randn(7, 8), "emb/toy_cold_item_MF_item_emb.pt")
    data = SimpleNamespace(mapped_item_content=np.random.rand(7, 3), item_content_dim=3)
    learner = DropoutNet_Learner(_args(model="DropoutNet", n_dropout=0.5), data, 8, torch.device("cpu"))
    assert not learner.embedding_dict["user_emb"].requires_grad
    assert not learner.embedding_dict["item_emb"].requires_grad
    assert any(p.requires_grad for p in learner.deepcf_encoder.parameters())


@pytest.mark.parametrize("k", [1, 5])
def test_patch_knn_matches_bruteforce(k):
    rng = np.random.default_rng(0)
    q, v = rng.random((30, 6), dtype=np.float32), rng.random((50, 6), dtype=np.float32)
    got = _exact_ip_topk(q, v, k, chunk=7)
    sims = q @ v.T
    want = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    np.testing.assert_allclose(np.take_along_axis(sims, got, 1), np.take_along_axis(sims, want, 1), rtol=1e-6)
