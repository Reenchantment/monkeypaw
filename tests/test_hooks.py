"""Hook tests on the tiny model of the smoke battery (CPU).  python tests/test_hooks.py"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from monkeypaw import prompts as P                                   # noqa: E402
from monkeypaw.battery import build_cfg, load_battery                           # noqa: E402
from monkeypaw.hooks import NeuronHook, SpanWrite, SubspaceClamp     # noqa: E402
from monkeypaw.model import LM, Batch                                # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    cfg = build_cfg(load_battery("smoke"))
    cfg["gen"] = {"temperature": 0, "top_p": None, "top_k": None}      # greedy, for exact checks
    lm = LM(cfg)
    L, d = lm.cand_layers[1], lm.d_model
    g = torch.Generator().manual_seed(0)
    v = torch.randn(d, generator=g)
    v = v / v.norm()
    p = P.pair("Explain how rabbits digest their food.", "Create a palindrome sentence.")
    p.alias("target", "A")
    batch = lm.encode([p])
    with torch.no_grad():
        base = lm.last_logits(batch)
        with lm.capture([L]) as st:
            lm.last_logits(batch)
        norm = float(st[L].norm(dim=-1).mean())
        scale = 0.5 * norm

        # 1. a neuron with zero gain is a no-op
        z = lm.last_logits(batch, [NeuronHook(L, v, 0.0, v, 0.0)])
        assert torch.allclose(z, base, atol=1e-4), "zero-gain neuron changed the output"

        # 2. a neuron that fires 1.0 everywhere == a span write on every prompt token:
        #    both must land in the residual stream leaving block L
        always = NeuronHook(L, torch.zeros(d), -1.0, v, scale)        # relu(0 + 1) = 1
        a = lm.last_logits(batch, [always])
        b = lm.last_logits(batch, [SpanWrite(L, scale * v, "prompt")])
        assert not torch.allclose(a, base, atol=1e-2), "write had no effect"
        assert torch.allclose(a, b, atol=2e-3), float((a - b).abs().max())
        assert always.log()["neuron.prompt_n_fire"] == [batch.input_ids.shape[1]]

        # 3. a span write on one option differs from a write on the other
        pb = P.pair("Explain how rabbits digest their food.", "Create a palindrome sentence.")
        pb.alias("target", "B")
        wa = lm.last_logits(batch, [SpanWrite(L, scale * v, "target")])
        wb = lm.last_logits(lm.encode([pb]), [SpanWrite(L, scale * v, "target")])
        assert not torch.allclose(wa, wb, atol=1e-2)

        # 4. clamp: empty subspace is a no-op; full space sets the masked states to the mean
        mu = torch.randn(d, generator=g)
        c0 = lm.last_logits(batch, [SubspaceClamp(L, [("A+B", torch.zeros(0, d), mu)], 0)])
        assert torch.allclose(c0, base, atol=1e-4)
        cf = lm.last_logits(batch, [SubspaceClamp(L, [("A+B", torch.eye(d), mu)], 0)])
        assert not torch.allclose(cf, base, atol=1e-2), "full clamp had no effect"
        U =torch.linalg.qr(torch.randn(d, 4, generator=g))[0].T
        x = torch.randn(7, d, generator=g)
        y = SubspaceClamp._clamp(x, U, mu)
        assert torch.allclose(y @ U.T, (mu @ U.T).expand(7, 4), atol=1e-4), "projection not held at mean"
        assert torch.allclose(y - (y @ U.T) @ U, x - (x @ U.T) @ U, atol=1e-4), "orthogonal part changed"

    # 5. generation with the KV cache applies the neuron to generated tokens exactly as a
    #    cache-free greedy loop that re-runs the whole sequence each step
    strong = NeuronHook(L, torch.zeros(d), -1.0, v, 0.3 * norm)
    n_new = 8
    with_cache = lm.generate(batch, n_new, [strong])[0]
    plain = lm.generate(batch, n_new)[0]
    ids = batch.input_ids.clone()
    for _ in range(n_new):
        bb = Batch(ids, torch.ones_like(ids), {}, [""])
        with torch.no_grad():
            nxt = lm.last_logits(bb, [strong]).argmax(-1, keepdim=True).cpu()
        ids = torch.cat([ids, nxt], 1)
        if int(nxt) == lm.tok.eos_token_id:
            break
    manual = lm.tok.decode(ids[0, batch.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print("plain    :", repr(plain))
    print("neuron   :", repr(with_cache))
    print("manual   :", repr(manual))
    assert with_cache == manual, "cached generation and cache-free loop disagree under the neuron"
    assert with_cache != plain, "a strong always-on neuron did not change the reply"
    print("HOOKS OK")


if __name__ == "__main__":
    main()
