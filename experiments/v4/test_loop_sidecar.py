"""v4 sidecar tests.

Part 1 (pure python, no torch) runs anywhere — it pins the numeric contract:
  gate composition, geometric prior, halting distribution, PonderNet weights, halt label.
Part 2 (torch) builds a tiny random-weight Qwen3 and checks the invariants that matter:
  T=1 == base logits bit-for-bit, LoRA off is a no-op, decode parity on the path eval actually uses.
It is skipped when torch is absent (i.e. on a machine without the GPU stack).

Run:  python test_loop_sidecar.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from loop_sidecar import (  # noqa: E402
    HAS_TORCH, LoopConfig, alpha_from_logit, compose_gate, expected_depth,
    geometric_prior, halt_label, halt_probs, ponder_weights, sigmoid,
)

FAILS = []


def check(name, cond, extra=""):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {extra}")
        FAILS.append(name)


def warn(name, cond, extra=""):
    """Informational: reported, but does not fail the suite. The cached decode path is in this class
    until it is made to match base.generate; until then eval runs generate_recompute."""
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  WARN {name} {extra}")


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ------------------------------------------------------------------ part 1: numeric contract

def test_contract():
    print("numeric contract")
    check("sigmoid(0)=0.5", close(sigmoid(0.0), 0.5))
    check("sigmoid monotone", sigmoid(-3) < sigmoid(0) < sigmoid(3))
    check("sigmoid stable at -800", close(sigmoid(-800.0), 0.0, 1e-12))
    check("alpha init ~0.05", close(alpha_from_logit(-2.90), 0.052, 5e-3))

    anchor, prev = [1.0, -2.0, 0.5], [9.0, 9.0, 9.0]
    check("gate alpha=0 is anchor", compose_gate(prev, anchor, 0.0) == anchor)
    check("gate alpha=1 is prev", compose_gate(prev, anchor, 1.0) == prev)
    check("gate convex", close(compose_gate(prev, anchor, 0.25)[0], 0.75 * 1.0 + 0.25 * 9.0))

    for T in (1, 2, 3, 4):
        g = geometric_prior(T, 0.5)
        check(f"prior sums to 1 (T={T})", close(sum(g), 1.0, 1e-12), sum(g))
        if T > 2:
            check(f"prior is geometric (T={T})", close(g[0], 0.5) and close(g[1], 0.25), g)
        if T > 1:
            check(f"prior tail is last pass (T={T})", close(g[-1], 0.5 ** (T - 1)), g)

    for lams in ([0.5, 0.5], [0.0, 0.0, 0.0], [0.9, 0.9, 0.9], [0.0]):
        ps = halt_probs(lams)
        check(f"halt sums to 1 {lams}", close(sum(ps), 1.0, 1e-12), sum(ps))
    check("halt first pass equals lambda", close(halt_probs([0.5, 0.5])[0], 0.5))
    check("halt never-stop -> last pass", close(halt_probs([0.0, 0.0, 0.0])[2], 1.0))
    check("halt always-stop -> first pass", close(halt_probs([1.0, 0.0])[0], 1.0))

    w, kl = ponder_weights([0.3, 0.3], beta=0.05)
    check("ponder weights positive", all(x > 0 for x in w), w)
    check("kl non-negative", kl >= 0, kl)
    w0, _ = ponder_weights([0.3, 0.3], beta=0.0)
    check("beta=0 -> sum w = 1", close(sum(w0), 1.0, 1e-12), sum(w0))

    check("E[depth] T=1", close(expected_depth([1.0]), 1.0))
    check("E[depth] uniform 3 passes ~2", close(expected_depth([1 / 3, 1 / 3, 1 / 3]), 2.0, 1e-9))

    check("halt label: big gain 0.2 -> keep looping", halt_label(1.0, 0.8) == 0)
    check("halt label: tiny gain 0.01 -> stop", halt_label(1.0, 0.99) == 1)
    check("halt label: delta boundary", halt_label(1.0, 0.98) == 0 and halt_label(1.0, 0.981) == 1)


# ------------------------------------------------------------------ part 2: torch invariants

def _tiny_base():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    kw = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
              num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
              attn_implementation="eager", tie_word_embeddings=False)
    try:
        cfg = Qwen3Config(**kw)
    except TypeError:
        kw.pop("attn_implementation")
        cfg = Qwen3Config(**kw)
    return Qwen3ForCausalLM(cfg).eval(), cfg


def test_torch():
    import torch
    from loop_sidecar import LoopedQwen3

    print("torch invariant")
    base, cfg_hf = _tiny_base()
    cfg = LoopConfig(n_layers=cfg_hf.num_hidden_layers, prelude_end=3, core_end=6, t_max=3)
    check("cfg describe", "core L3-5" in cfg.describe(), cfg.describe())

    ids = torch.randint(0, cfg_hf.vocab_size, (2, 5))
    with torch.no_grad():
        ref = base(input_ids=ids).logits

    looped = LoopedQwen3(base, cfg, core_lora=False).eval()
    with torch.no_grad():
        out1, info1 = looped(ids, depth=1)
    check("T=1 logits bit-for-bit", torch.equal(ref, out1),
          f"max|d|={float((ref - out1).abs().max()):.3e}")
    # left-padded batch: the case that failed on the real model (max|delta| 22.2 before the fix)
    # Only the *unmasked* positions are comparable: a fully-masked query row has no valid attention
    # distribution, so its logits are arbitrary in both models.
    pad_ids = torch.cat([torch.zeros(2, 3, dtype=ids.dtype), ids[:, :2]], dim=1)
    pad_mask = torch.cat([torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 2, dtype=torch.long)], dim=1)
    with torch.no_grad():
        ref_pad = base(input_ids=pad_ids, attention_mask=pad_mask).logits
        out_pad, _ = looped(pad_ids, attention_mask=pad_mask, depth=1)
    real = pad_mask.bool()
    d_pad = (ref_pad[real] - out_pad[real]).abs().max()
    check("T=1 parity with left padding (real positions)", float(d_pad) == 0.0, f"max|d|={float(d_pad):.3e}")
    check("T=1 no halt probs", info1["halt_p"] == [])
    check("T=1 alpha=0", all(a == 0.0 for a in info1["alpha"]), info1["alpha"])

    with torch.no_grad():
        looped.sidecar.gate.alpha_logit.data = torch.tensor([0.0, 0.0, 0.0])
        out2, info2 = looped(ids, depth=2)
        out3, info3 = looped(ids, depth=3)
    check("T=2 logits finite", torch.isfinite(out2).all())
    check("T=2 shape", tuple(out2.shape) == tuple(ref.shape))
    check("T=2 halting probs length 1", len(info2["halt_p"]) == 1)
    check("T=2 alpha nonzero", any(a > 0 for a in info2["alpha"][1:]), info2["alpha"])
    check("T=3 halting probs length 2", len(info3["halt_p"]) == 2)
    check("T=3 differs from T=2", not torch.equal(out2, out3))

    with torch.no_grad():
        p = looped.sidecar.halt(torch.zeros(4, cfg_hf.hidden_size))
    check("halt head starts < tau", float(p.max()) < cfg.halt_tau, float(p.max()))

    # LoRA: attached to the core, off at init, and a genuine no-op until B has weight
    looped_l = LoopedQwen3(base, cfg, core_lora=True).eval()
    n_core = cfg.core_end - cfg.prelude_end
    check("lora attached to every core layer", len(looped_l._lora) == 7 * n_core, len(looped_l._lora))
    check("lora off at init", all(not m.enabled for m in looped_l._lora))
    with torch.no_grad():
        off1, _ = looped_l(ids, depth=1)
    check("lora off -> T=1 bit-for-bit", torch.equal(ref, off1))

    with torch.no_grad():
        looped_l.sidecar.gate.alpha_logit.data = torch.tensor([0.0, 0.0, 0.0])
        base2, _ = looped_l(ids, depth=2)
        looped_l.set_loop_adapter(True)
        on2, _ = looped_l(ids, depth=2)
    check("lora enabled at init is a no-op (B=0)", torch.equal(base2, on2))
    with torch.no_grad():
        for m in looped_l._lora:
            m.B.normal_(0, 0.02)
        on3, _ = looped_l(ids, depth=2)
        looped_l.set_loop_adapter(False)
    check("lora with weight -> output moves", not torch.equal(base2, on3))
    check("trainable params > 0", sum(p.numel() for p in looped_l.trainable_parameters()) > 0)

    # Decode. eval runs generate_recompute (no KV cache), so depth=1 must equal base.generate.
    # The cached path is informational: it is only used for a number after `parity` on Kaggle prints
    # DECODE PARITY (cached) PASSED.
    with torch.no_grad():
        want = base.generate(input_ids=ids, max_new_tokens=6, do_sample=False, pad_token_id=0, use_cache=True)
        want = want[:, ids.shape[1]:]
        got = looped.generate_recompute(ids, depth=1, max_new_tokens=6, temperature=None, top_k=0)
    check("decode parity T=1 (recompute = eval path)", torch.equal(want, got),
          f"want={want[0].tolist()} got={got[0].tolist()}")
    with torch.no_grad():
        got_c = looped.generate_looped(ids, depth=1, max_new_tokens=6, temperature=None, top_k=0)
    warn("decode parity T=1 (cached path)", torch.equal(want, got_c),
          f"cached={got_c[0].tolist()} -> keep --recompute 1 until this passes on GPU")
    with torch.no_grad():
        got3 = looped.generate_recompute(ids, depth=3, max_new_tokens=5, temperature=None, top_k=0)
    check("decode T=3 runs", got3.shape[1] == 5)


def main():
    test_contract()
    if HAS_TORCH:
        try:
            test_torch()
        except Exception:
            import traceback
            traceback.print_exc()
            FAILS.append("torch invariant crashed (see traceback above)")
    else:
        print("torch missing -> skip torch invariant tests (run these on Kaggle before any training)")
    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {FAILS}")
        raise SystemExit(1)
    print("ALL LOOP SIDECAR TESTS PASSED")


if __name__ == "__main__":
    main()
