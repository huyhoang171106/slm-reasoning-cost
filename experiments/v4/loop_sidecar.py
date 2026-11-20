"""v4: loop sidecar for Qwen3-1.7B — recurrent depth over a frozen mid stack.

Base weights are frozen. The trainable sidecar is:
  WorkspaceGate   convex, RMS-matched mix of the anchor state and the returning state (per pass)
  PassEmbedding   small learned vector per pass so the core knows which pass it is on
  HaltingHead     sigmoid over the collapsed core state -> stop looping this token
  core LoRA       PEFT adapters on the looped span, ON for pass >= 1, OFF for pass 0

Invariant that must never break: T=1 reproduces the base model bit-for-bit. `test_loop_sidecar.py`
checks it on CPU with a tiny random-weight Qwen3; step 1 of `docs/plan_v4_loop_sidecar.md` re-checks
it against the real 1.7B weights on GPU before anything is trained.

The numeric contract (gate, geometric prior, halting distribution, PonderNet weights, halt label) is
plain python with no torch dependency, so it is testable on a machine without a GPU.

KV policy: each core pass runs over ONE cache region. We do not append one pass's KVs after another —
that would multiply cache memory by T. Training and the depth sweep run with use_cache=False; a
serving plugin (needed for real throughput numbers) is out of scope for v4 and stated as a limitation.
"""
import inspect
import math

__all__ = [
    "HAS_TORCH", "HAS_PEFT", "sigmoid", "alpha_from_logit", "compose_gate", "geometric_prior",
    "halt_probs", "ponder_weights", "expected_depth", "halt_label", "LoopConfig",
]


try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except Exception:  # analysis-only machine
    torch = None
    nn = None
    HAS_TORCH = False

HAS_PEFT = False  # LoRA is implemented in this file (LoRALinear); peft is no longer required


# ----------------------------------------------------------------------------- numeric contract

def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def alpha_from_logit(logit):
    """Gate opening in [0, 1]. Default logit -2.90 -> alpha ~0.052, so early passes stay near identity."""
    return sigmoid(logit)


def compose_gate(h_prev, h_anchor, alpha):
    """h_in = (1 - alpha) * h_anchor + alpha * h_prev, with h_prev already scale-matched."""
    return [(1.0 - alpha) * a + alpha * p for a, p in zip(h_anchor, h_prev)]


def geometric_prior(t_max, lam=0.5):
    """p_G over passes 1..t_max. The tail mass lands on t_max so the distribution sums to 1."""
    ps, left = [], 1.0
    for t in range(1, t_max + 1):
        if t < t_max:
            p = lam * left
            left -= p
            ps.append(p)
        else:
            ps.append(left)
    return ps


def halt_probs(lambdas):
    """P(stop at pass t) = lambda_t * prod_{u<t}(1 - lambda_u); the tail is forced onto the last pass."""
    ps, left = [], 1.0
    for i, lam in enumerate(lambdas):
        if i < len(lambdas) - 1:
            p = lam * left
            left -= p
            ps.append(p)
        else:
            ps.append(left)
    return ps


def ponder_weights(lambdas, beta=0.05, prior=None):
    """Per-pass training weight p_t/stop_mass + beta * p_G(t), plus the KL term.

    The beta * KL term is what stops the halting head from buying accuracy by always running max depth.
    """
    ps = halt_probs(lambdas)
    if prior is None:
        prior = geometric_prior(len(ps))
    total = sum(ps) or 1.0
    w = [p / total + beta * g for p, g in zip(ps, prior)]
    kl = [p * math.log(p / g) for p, g in zip(ps, prior) if p > 0 and g > 0]
    return w, sum(kl)


def expected_depth(ps):
    return sum((t + 1) * p for t, p in enumerate(ps))


def halt_label(ce_without_pass, ce_with_pass, gain_delta=0.02):
    """1 = another core pass is not worth it (settled), 0 = keep looping."""
    return 1 if (ce_without_pass - ce_with_pass) < gain_delta else 0


# ----------------------------------------------------------------------------- config

class LoopConfig:
    """Spans are [start, end) on the base decoder stack. Same shape as the reference recipe:
    prelude runs once, core loops, coda runs once, the last layers and lm_head stay frozen."""

    def __init__(self, n_layers=28, prelude_end=10, core_end=22, t_max=3, halt_tau=0.50,
                 rank=16, lora_alpha=32, lora_dropout=0.05, alpha_logit_init=-2.90,
                 pass_emb_scale=0.1, beta=0.05, halt_gain_delta=0.02,
                 freeze_last=2):
        assert 0 < prelude_end < core_end <= n_layers, "need prelude < core <= end"
        self.n_layers = n_layers
        self.prelude_end = prelude_end
        self.core_end = core_end
        self.t_max = t_max
        self.halt_tau = halt_tau
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.alpha_logit_init = alpha_logit_init
        self.pass_emb_scale = pass_emb_scale
        self.beta = beta
        self.halt_gain_delta = halt_gain_delta
        self.freeze_last = freeze_last

    @property
    def core_span(self):
        return (self.prelude_end, self.core_end)

    @property
    def coda_span(self):
        return (self.core_end, self.n_layers)

    def describe(self):
        return (f"prelude L0-{self.prelude_end - 1} | core L{self.prelude_end}-{self.core_end - 1} "
                f"(T<={self.t_max}) | coda L{self.core_end}-{self.n_layers - 1}")

