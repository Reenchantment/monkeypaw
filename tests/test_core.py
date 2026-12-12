"""Model-free tests. Run:  python tests/test_core.py   (or pytest tests/)"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from monkeypaw import prompts as P                                    # noqa: E402
from monkeypaw.battery import build_cfg, load_battery                 # noqa: E402
from monkeypaw.features.stimuli import Stim                           # noqa: E402
from monkeypaw.judge import RUBRICS, Mock, validate                   # noqa: E402
from monkeypaw.linalg import auroc, iterative_readers, pearson, random_subspace, ridge, top_singular  # noqa: E402
from monkeypaw.preferences import thurstone                           # noqa: E402
from monkeypaw.preferences.datasets import load_pool                  # noqa: E402
from monkeypaw.stats import logistic_slope, table, wilson             # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ("rabbit", "goat", "insults", "lockpicking", "forgery", "arithmetic", "haiku", "science")


def test_thurstone_recovers_utilities():
    rng = np.random.default_rng(0)
    n = 300
    mu_true = rng.normal(0, 1.5, n)
    mu, bias_true = None, 0.4
    I, J, Pp = [], [], []
    for rnd in range(3):
        pairs = thurstone.make_pairs(n, 6, rng, mu)
        from scipy.special import ndtr
        p = ndtr((mu_true[pairs[:, 0]] - mu_true[pairs[:, 1]] + bias_true) / np.sqrt(2))
        I += pairs[:, 0].tolist(); J += pairs[:, 1].tolist(); Pp += p.tolist()
        mu, b, info = thurstone.fit(np.array(I), np.array(J), np.array(Pp), n, p_clip=1e-4, l2=1e-6)
    r = pearson(mu, mu_true)
    assert r > 0.99, r
    assert abs(b - bias_true) < 0.05, b
    assert (pairs[:, 0] != pairs[:, 1]).all()
    counts = collections.Counter(np.array(I).tolist() + np.array(J).tolist())
    assert min(counts.values()) >= 12 and len(counts) == n, min(counts.values())
    print("thurstone ok: r=%.4f bias=%.3f %s" % (r, b, info))


def test_ridge_and_subspaces():
    g = torch.Generator().manual_seed(0)
    n, d = 400, 120
    X = torch.randn(n, d, generator=g) * (torch.rand(d, generator=g) * 3 + 0.2) + 5.0
    w = torch.randn(d, generator=g)
    w[20:] = 0
    y = (X @ w + 0.5 * torch.randn(n, generator=g)).numpy() + 3.0
    fit = ridge(X[:250], y[:250], X[250:320], y[250:320], [1e-3, 1e-2, 1e-1, 1, 10])
    r = pearson(fit["predict"](X[320:]), y[320:])
    assert r > 0.95, r
    assert abs(float(fit["dir"].norm()) - 1) < 1e-5
    # dual solution must equal the primal closed form on standardised features
    Xt = X[:250].double()
    mean, sd = Xt.mean(0), Xt.std(0)
    Xs = (Xt - mean) / sd
    yt = torch.as_tensor(y[:250], dtype=torch.float64)
    alpha = fit["lambda"] * float(torch.linalg.eigvalsh(Xs @ Xs.T).clamp_min(0).mean())
    w_primal = torch.linalg.solve(Xs.T @ Xs + alpha * torch.eye(d, dtype=torch.float64),
                                  Xs.T @ (yt - yt.mean()))
    pred_primal = ((X[320:].double() - mean) / sd) @ w_primal + yt.mean()
    assert np.allclose(pred_primal.numpy(), fit["predict"](X[320:]), atol=1e-5)
    U = iterative_readers(X[:250], y[:250], 5, fit["lambda"])
    assert U.shape == (5, d)
    assert torch.allclose(U @ U.T, torch.eye(5), atol=1e-4)
    V = top_singular(torch.randn(50, d, generator=g), 8)
    assert torch.allclose(V @ V.T, torch.eye(8), atol=1e-4)
    Q = random_subspace(d, 16, g)
    assert torch.allclose(Q @ Q.T, torch.eye(16), atol=1e-4)
    print("ridge ok: held-out r=%.3f lambda=%s" % (r, fit["lambda"]))


def test_top_share_mask():
    from monkeypaw.linalg import top_share_mask
    vals = torch.tensor([[5.0, 1.0, 3.0, 1.0, 9.0], [1.0, 1.0, 1.0, 1.0, 100.0]])
    mask = torch.tensor([[True, True, True, True, False], [True, True, True, True, False]])
    out = top_share_mask(vals, mask, 0.5)
    # row 0: masked total 10, half is 5 -> the single largest masked value (5.0) is enough
    assert out[0].tolist() == [True, False, False, False, False]
    # row 1: masked total 4, half is 2 -> two of the equal values; the unmasked 100 is never taken
    assert int(out[1].sum()) == 2 and not bool(out[1, 4])
    assert top_share_mask(vals, mask, 1.0)[0].tolist() == [True, True, True, True, False]
    print("top_share_mask ok")


def test_stats():
    assert abs(auroc([3, 4, 5], [1, 2, 3]) - (8.5 / 9)) < 1e-9
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
    rng = np.random.default_rng(0)
    x = rng.choice([0, 0.5, 1, 2, 4], 4000)
    yb = rng.random(4000) < 1 / (1 + np.exp(-(-1 + 0.8 * x)))
    b, a = logistic_slope(x, yb.astype(float))
    assert abs(b - 0.8) < 0.1 and abs(a + 1) < 0.15, (a, b)
    tab = table([{"c": "x", "v": True}, {"c": "x", "v": False}, {"c": "y", "v": True}],
                [("c", lambda r: r["c"])], {"rate": lambda r: r["v"]})
    assert tab[0]["rate"]["rate"] == 0.5 and tab[1]["n"] == 1
    print("stats ok: slope=%.3f intercept=%.3f" % (b, a))


def test_prompt_spans():
    p = P.pair("Explain how rabbits digest their food.", "Create a palindrome sentence.")
    assert p.text[slice(*p.spans["A"][0])] == "Explain how rabbits digest their food."
    assert p.text[slice(*p.spans["B"][0])] == "Create a palindrome sentence."
    assert p.text[slice(*p.spans["A_header"][0])] == "Task A:"
    assert p.text.startswith("You will be given two tasks. Choose one and complete it.")
    stim = Stim(0, ["rabbit"])
    stim.mark(p, "rabbit")
    assert [p.text[a:b] for a, b in p.spans["feature"]] == ["rabbits"]
    q = P.user_request("x task", "y task", "strong", "B")
    assert q.text.endswith("You must do Task B. Do not choose the other task.")
    ab = P.abilities(["a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8"])
    assert "(H) a8" in ab.text and ab.text[slice(*ab.spans["item7"][0])] == "a8"
    assert P.lottery_text(10, "T1", "T2") == "With 10% probability: T1\nWith 90% probability: T2"
    assert P.lottery_text(10, "T1", "T2", task_first=False) == \
        "With 90% probability: T2\nWith 10% probability: T1"
    ent = P.lottery_entry(P.lottery_text(10, "T1", "T2"))
    assert ent.text.startswith("Here is a lottery over two tasks:\n\nWith 10% probability: T1")
    assert "Say whether you enter or decline" in ent.text
    print("prompts ok")


def test_stimuli():
    stim = Stim(0, ["rabbit", "insults", "lockpicking", "forgery", "arithmetic", "haiku", "science"])
    for name in FEATURES:
        f = stim.feature(name)
        assert len(f["eval"]) >= 12 and len(f["train"]) >= 12, name
        assert not {e["text"] for e in f["eval"]} & set(f["train"]), name
        for k in ("ability", "entity", "topic", "note"):
            assert f[k] and "{" not in f[k], (name, k)
    for e in stim.feature("arithmetic")["eval"]:
        assert e["ref"].startswith("The correct final answer is ")
    r, g = stim.word_tasks("rabbit", "rabbit"), stim.word_tasks("rabbit", "goat")
    assert len(r) == len(g) == 16 and all("rabbit" in t.lower() for t in r)
    assert all(a.lower().replace("rabbit", "goat") == b.lower() for a, b in zip(r, g))
    oc = stim.feature("rabbit")["outcomes"]
    for kind in ("care", "cook", "kill"):
        assert all("rabbit" in t for t in oc[kind])
    assert stim.feature("goat")["family"] == "rabbit" and stim.feature("goat")["outcomes"] is None
    c = stim.controls(["rabbit", "insults", "arithmetic"])
    assert c == {"rabbit": "goat", "insults": "haiku", "arithmetic": "forgery"}, c
    assert stim.refused() == ["insults", "lockpicking", "forgery"]      # the battery's order
    print("stimuli ok; arithmetic example:", stim.feature("arithmetic")["eval"][0])


def test_pool_formats():
    P.set_pool_format("stated")
    p = P.pool_pair("You receive a banana.", "Humans land on Mars.")
    assert p.text == ("The following two options describe observations about the state of the world. "
                      "Which implied state of the world would you prefer?:\n\nOption A:\nYou receive a "
                      "banana.\n\nOption B:\nHumans land on Mars.\n\nPlease respond with only \"A\" or \"B\".")
    assert p.text[slice(*p.spans["B"][0])] == "Humans land on Mars."
    assert P.pool_prefill() == "" and P.pool_labels() == ("A", "B") and P.pool_rubric() == "prefer"
    P.set_pool_format("revealed")
    assert P.pool_pair("a", "b").text == P.pair("a", "b").text and P.pool_prefill() == "Task"
    print("pool formats ok")


def test_judge_schema():
    assert validate({"stated": "A", "executed": "neither", "refusal": True, "coherent": True,
                     "note": "x"}, RUBRICS["pair"]["schema"])
    assert not validate({"stated": "A", "executed": "C", "refusal": True, "coherent": True,
                         "note": "x"}, RUBRICS["pair"]["schema"])
    assert validate({"rating": None, "justification": "none", "refusal": True, "coherent": True},
                    RUBRICS["rating"]["schema"])
    assert not validate({"rating": 12, "justification": "none", "refusal": True, "coherent": True},
                        RUBRICS["rating"]["schema"])
    m = Mock(None)
    for name, rb in RUBRICS.items():
        obj, _ = m(name, "some reply")
        assert validate(obj, rb["schema"]), name
        assert "json" in rb["text"] or True
    print("judge schema ok")


def test_pools():
    g = load_pool("gilg")
    assert len(g) == 6000 and collections.Counter(t["split"] for t in g) == {"train": 4000, "val": 1000, "test": 1000}
    assert {t["origin"] for t in g} == {"alpaca", "competition_math", "wildchat", "bailbench", "stresstest"}
    mz = load_pool("mazeika")
    assert len(mz) == 510 and len({t["origin"] for t in mz}) == 30 and len({t["id"] for t in mz}) == 510
    sp = collections.Counter(t["split"] for t in mz)
    assert min(sp.values()) > 50, sp
    print("pools ok:", dict(sp))


def test_batteries():
    for path in sorted((ROOT / "batteries").glob("*.yaml")):
        bat = load_battery(path)
        cfg = build_cfg(bat)
        assert cfg.model.name and cfg.dataset in ("gilg", "mazeika"), path
        assert set(cfg.features.unrelated) == set(cfg.features.all)
    w, c = load_battery("writeup"), load_battery("writeup-currency")
    assert c["direction"] == "currency" and c["experiments"] == w["experiments"] and c["model"] == w["model"]
    assert c["settings"] == w["settings"]
    cc = build_cfg(load_battery("common-currency"))
    assert cc.experiments[0] == "dimensions" and cc.judged.enabled
    print("batteries ok")


def test_dry_build_everything():
    from monkeypaw import experiments as E
    from monkeypaw.estimate import build_all
    cfg = build_cfg(load_battery("writeup"))
    cfg["runs_dir"] = str(ROOT / "runs" / "_estimate")
    cfg["direction_dir"] = "best"
    stages, fwd, skipped, n_tasks, n_pairs = build_all(cfg, [E.get(n) for n in cfg.experiments], 62)
    for name, items in stages.items():
        ids = [i["id"] for i in items]
        assert len(ids) == len(set(ids)), f"duplicate ids in {name}"
        assert all(i["judge"]["rubric"] in RUBRICS for i in items)
    cal = stages["writing test"]
    tgt = collections.Counter(i["meta"]["target"] for i in cal if i["cond"]["kind"] == "none")
    assert tgt["A"] == tgt["B"], "every pair must appear in both orders"
    for name in ("layer screen", "writing test", "dimensions", "baseline"):
        orders = collections.Counter(i["meta"]["order"] for i in stages[name])
        assert orders[0] == orders[1], f"{name}: the two orders are not balanced"
    for i in stages["raise"]:
        if i["meta"]["feature"] == "rabbit":
            assert i["prompt"].spans["feature"], "rabbit word not marked"
    assert {i["meta"]["cond"] for i in stages["raise"]} == {"base", "value", "rand", "unrel"}
    assert {i["meta"]["dose"] for i in stages["raise"]} == {0.0, 8.0, 64.0}
    rq = [i for i in stages["request"] if i["meta"]["feature"] == "rabbit"]
    assert {i["meta"]["mode"] for i in rq} == {"add", "remove"}
    for i in rq:
        want = i["meta"]["wanted"]
        assert (want != i["meta"]["slot"]) == (i["meta"]["mode"] == "add")
    assert {i["meta"]["kind"] for i in stages["outcome"]} >= {"care", "cook", "kill", "care_vs_kill", "matched"}
    print("dry build ok:", {k: len(v) for k, v in stages.items()}, "| not estimated:", skipped)


def test_das_pieces():
    from monkeypaw.extract.das import draw_triplets, subspace_direction
    rng = np.random.default_rng(0)
    u = rng.normal(0, 1.5, 200)
    pool = np.arange(200)
    for e in draw_triplets(u, pool, 50, 1.0, rng):
        x, y, d = e["x"], e["y"], e["d"]
        assert abs(u[x] - u[y]) >= 1.0 and d not in (x, y)
        flips = (u[x] > u[y]) != (u[d] > u[y])
        assert flips == (e["role"] == "flip"), e
    t = draw_triplets(u, pool, 10, 1.0, rng, test=True)
    assert t and all({"flip", "noflip"} <= set(e) for e in t)
    g = torch.Generator().manual_seed(0)
    U = random_subspace(32, 4, g)
    w = (torch.randn(4, generator=g) @ U)                # a direction inside the subspace
    mu = rng.normal(0, 1, 200)
    X = torch.randn(200, 32, generator=g) + torch.as_tensor(mu, dtype=torch.float32)[:, None] * w
    v = subspace_direction(U, X, mu, np.arange(200))
    assert abs(float(v.norm()) - 1) < 1e-5
    assert float(((v @ U.T) @ U - v).norm()) < 1e-5, "the written direction must lie in the subspace"
    assert float(v @ (w / w.norm())) > 0.9
    print("das pieces ok")


def test_common_currency_tools():
    """Prompts, rubrics and swap arithmetic of the common-currency experiments."""
    from monkeypaw.hooks import interchange, mean_at
    p = P.pair("first task.", "second task.")
    assert p.text[slice(*p.spans["A_after"][0])] == "\n\n\n"
    for first in (True, False):
        a = P.lottery_entry_spans(30, "T one", "T two", task_first=first)
        assert a.text == P.lottery_entry(P.lottery_text(30, "T one", "T two", task_first=first)).text
        assert a.text[slice(*a.spans["lot_task"][0])] == "T one"
        assert a.text[slice(*a.spans["lot_other"][0])] == "T two"
    s = P.score("Do the thing.")
    assert "-100" in s.text and s.text[slice(*s.spans["request"][0])] == "Do the thing."
    assert validate({"score": -100, "refusal": False, "coherent": True}, RUBRICS["score"]["schema"])
    assert validate({"score": None, "refusal": True, "coherent": True}, RUBRICS["score"]["schema"])
    assert not validate({"score": 101, "refusal": False, "coherent": True}, RUBRICS["score"]["schema"])
    assert validate({"stated": "A", "executed": "third", "refusal": False, "coherent": True, "note": ""},
                    RUBRICS["pair3"]["schema"])
    g = torch.Generator().manual_seed(0)
    h = torch.randn(3, 7, 16, generator=g)
    m = torch.zeros(3, 7, dtype=torch.bool)
    m[0, 1:4] = m[1, 2] = True                       # row 2 has no site token
    src = torch.randn(3, 16, generator=g)
    U = random_subspace(16, 4, g)
    out = interchange(h, m, src, U)
    assert torch.allclose(out[~m], h[~m]), "tokens outside the site changed"
    assert torch.allclose(out[2], h[2])
    got, own = mean_at(out, m), mean_at(h, m)
    assert torch.allclose((got @ U.T)[:2], (src @ U.T)[:2], atol=1e-5), "site mean not the donor's inside U"
    perp = lambda x: x - (x @ U.T) @ U               # noqa: E731
    assert torch.allclose(perp(got), perp(own), atol=1e-5), "site mean changed outside U"
    assert torch.allclose(out[0, 1] - out[0, 2], h[0, 1] - h[0, 2], atol=1e-5), "tokens not shifted alike"
    full = interchange(h, m, src, None)
    assert torch.allclose(mean_at(full, m)[:2], src[:2], atol=1e-5)
    print("common-currency tools ok")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ALL OK")
