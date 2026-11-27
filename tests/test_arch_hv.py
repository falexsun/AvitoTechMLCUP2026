"""Сеть hivaze (`--arch hv`): формы, маски, пустая история, равноправие кандидатов, нулевой старт извлечения."""

import torch

from avito_cup.data import EMB_DIM
from avito_cup.models.nn_ranker import F_COLS, HistoryRanker, HistoryRetrieval


def unit(*shape):
    x = torch.randn(*shape)
    return x / x.norm(dim=-1, keepdim=True)


def make_batch(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    b, m, h = 3, 7, 9
    c_mask = torch.ones(b, m, dtype=torch.bool)
    c_mask[1, 5:] = False
    h_mask = torch.ones(b, h, dtype=torch.bool)
    h_mask[1, 4:] = False
    h_mask[2] = False  # лента без истории
    c_emb, h_emb = unit(b, m, EMB_DIM), unit(b, h, EMB_DIM)
    c_emb[0, 2] = 0.0  # кандидат без эмбеддинга
    h_emb[0, 3] = 0.0  # событие без эмбеддинга
    c_emb[~c_mask] = 0.0
    h_emb[~h_mask] = 0.0
    c_miss = (c_emb.abs().sum(-1) == 0).float()
    return {
        "c_emb": c_emb,
        "c_miss": c_miss,
        "c_cat": torch.randint(0, 64, (b, m), generator=g),
        "c_f": torch.rand(b, m, len(F_COLS), generator=g),
        "c_mask": c_mask,
        "h_emb": h_emb,
        "h_cat": torch.randint(0, 64, (b, h), generator=g),
        "h_type": torch.randint(0, 16, (b, h), generator=g),
        "h_src": torch.randint(0, 32, (b, h), generator=g),
        "h_mask": h_mask,
        "user": unit(b, EMB_DIM),
    }


def model(**kw):
    torch.manual_seed(0)
    return HistoryRanker(dim=32, heads=4, layers=2, dropout=0.0, arch="hv", **kw).eval()


def test_shapes_masks_and_empty_history():
    b = make_batch()
    s = model()(b)
    assert s.shape == b["c_mask"].shape
    assert torch.isfinite(s[b["c_mask"]]).all()
    assert (s[~b["c_mask"]] == -1e4).all()


def test_candidates_are_exchangeable():
    b = make_batch()
    net = model()
    s = net(b)
    perm = torch.tensor([4, 0, 3, 1, 2])  # лента 1: 5 настоящих кандидатов
    b2 = {k: v.clone() for k, v in b.items()}
    for k in ("c_emb", "c_miss", "c_cat", "c_f"):
        b2[k][1, :5] = b[k][1, perm]
    s2 = net(b2)
    assert torch.allclose(s2[1, :5], s[1, perm], atol=1e-5)


def test_retrieval_starts_at_zero_and_learns():
    b = make_batch()
    r = HistoryRetrieval(32, 16, 0.0)
    h_has = b["h_mask"] & (b["h_emb"].abs().sum(-1) > 0)
    cos = torch.einsum("bmd,bhd->bmh", b["c_emb"], b["h_emb"]) * h_has[:, None, :]
    out = r(b["c_emb"], b["h_emb"], h_has, b["h_type"], b["h_src"], cos, b["c_miss"] > 0)
    assert out.shape == (3, 7, 32)
    assert torch.equal(out, torch.zeros_like(out))
    out.sum().backward()
    assert r.out.weight.grad.abs().sum() > 0


def test_backward_reaches_new_blocks():
    b = make_batch()
    net = model().train()
    s = net(b)
    s.masked_fill(~b["c_mask"], 0.0).sum().backward()
    for name in (
        "eu.weight",
        "h_enc.attn.q.weight",
        "cross.0.attn.sim_scale",
        "sets.1.attn.gate.weight",
        "wide.weight",
    ):
        g = dict(net.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name


def test_domain_uses_p_and_defaults_to_random_row():
    b = make_batch()
    net = model(domain=True)
    with torch.no_grad():
        net.domain.weight[0] = 5.0  # строка «порядок прода»
    s_val = net(b)  # без p — строка случайного порядка, как на val / test
    s_rand = net({**b, "p_rand": torch.ones(3)})
    s_prod = net({**b, "p_rand": torch.zeros(3)})
    assert torch.allclose(s_val, s_rand, atol=1e-5)
    assert not torch.allclose(s_val[b["c_mask"]], s_prod[b["c_mask"]], atol=1e-3)


def test_aux_pos_loss_ignores_random_feeds():
    from avito_cup.models.nn_ranker import aux_pos_loss

    torch.manual_seed(0)
    scores, mask = torch.randn(2, 5), torch.ones(2, 5, dtype=torch.bool)
    pos = torch.tensor([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]])
    only_first = aux_pos_loss(scores, pos, mask, torch.tensor([1.0, 0.0]))
    first = aux_pos_loss(scores[:1], pos[:1], mask[:1], torch.tensor([1.0]))
    assert torch.allclose(only_first, first)
    good = aux_pos_loss(-pos.float(), pos, mask, torch.ones(2))  # скор по порядку показа — лосс меньше
    bad = aux_pos_loss(pos.float(), pos, mask, torch.ones(2))
    assert good < bad
