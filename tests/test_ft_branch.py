"""Ветка дообучения на val (`finetune_val.py --extra-ft`): нулевой старт, третья строка домена, градиент, центральность."""

import numpy as np
import torch

from avito_cup.models.nn_ranker import HistoryRanker
from tests.test_arch_hv import make_batch


def hv(**kw):
    torch.manual_seed(0)
    return HistoryRanker(dim=32, heads=4, layers=2, dropout=0.0, arch="hv", **kw).eval()


def with_ftx(b, n=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    b = dict(b)
    b["c_ftx"] = torch.randn(*b["c_mask"].shape, n, generator=g) * 5 + 2
    return b


def test_branch_starts_exactly_at_base_model_with_domain():
    b = with_ftx(make_batch())
    net = hv(domain=True)
    with torch.no_grad():
        net.domain.weight[1] += 1.0  # строки домена различаются
    s0 = net(b)
    net.add_ft_branch(torch.full((3,), 2.0), torch.full((3,), 5.0))
    assert net.domain.num_embeddings == 3 and net.dom_row == 2
    assert torch.equal(net.domain.weight[2], net.domain.weight[1])
    assert torch.allclose(net(b), s0, atol=1e-6)


def test_branch_learns_and_reads_features():
    b = with_ftx(make_batch())
    net = hv(domain=True)
    net.add_ft_branch(torch.zeros(3), torch.ones(3))
    net.train()
    s = net(b)
    s[b["c_mask"]].sum().backward()
    assert net.ftx[-1].weight.grad.abs().sum() > 0
    assert net.domain.weight.grad[2].abs().sum() > 0  # val-батч без p_rand учит строку «дообучение»
    assert net.domain.weight.grad[1].abs().sum() == 0
    net.eval()
    with torch.no_grad():
        net.ftx[-1].weight.normal_()
    b2 = dict(b)
    b2["c_ftx"] = b["c_ftx"].flip(1)  # другие значения признаков -> другой скор
    assert not torch.allclose(net(b), net(b2))


def test_model_without_domain_and_without_branch_input():
    b = make_batch()
    net = hv()
    s0 = net(b)
    net.add_ft_branch(torch.zeros(2), torch.ones(2))
    assert not hasattr(net, "dom_row")
    assert torch.allclose(net(b), s0)  # без c_ftx в батче ветка молчит


def test_centrality():
    from scripts.build_ft_context import centrality

    table = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]], np.float32)
    # лента 0: кандидаты 0, 1, без эмбеддинга; лента 1: один кандидат
    out = centrality(np.array([3, 1]), np.array([0, 1, -1, 2]), table)
    m = np.array([1.0, 1.0]) / np.sqrt(2)
    assert np.allclose(out[:2], [m[0], m[1]], atol=1e-6)
    assert out[2] == 0.0
    assert np.isclose(out[3], 1.0, atol=1e-6)
