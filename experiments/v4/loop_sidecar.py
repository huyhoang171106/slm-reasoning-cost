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
    "LoopConfig", "HAS_TORCH", "HAS_PEFT",
    "sigmoid", "alpha_from_logit", "compose_gate", "geometric_prior",
    "halt_probs", "ponder_weights", "expected_depth", "halt_label",
    "LoopSidecar", "LoopedQwen3",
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


if HAS_TORCH:

    try:
        from transformers.cache_utils import DynamicCache
    except Exception:  # older transformers
        DynamicCache = None
    try:
        from transformers.masking_utils import create_causal_mask as _lib_create_causal_mask
    except Exception:
        _lib_create_causal_mask = None

    def scale_to_rms(x, ref):
        """Rescale x so its RMS matches ref. Keeps a returning state comparable to the anchor
        without changing the residual stream's own scale (which would break pass-0 parity)."""
        rms_x = x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
        rms_r = ref.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
        return x * (rms_r / rms_x)

    class WorkspaceGate(nn.Module):
        """alpha is learned per pass; pass 0 is pinned to 0 so it is exactly the anchor."""

        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.alpha_logit = nn.Parameter(torch.full((cfg.t_max,), float(cfg.alpha_logit_init)))

        def alpha(self, t):
            if t == 0:
                return torch.zeros((), device=self.alpha_logit.device, dtype=self.alpha_logit.dtype)
            return torch.sigmoid(self.alpha_logit[t - 1])

        def forward(self, h_prev, h_anchor, t):
            if t == 0:
                return h_anchor
            a = self.alpha(t)
            return (1.0 - a) * h_anchor + a * scale_to_rms(h_prev, h_anchor)

    class PassEmbedding(nn.Module):
        """Zero-initialised, and never applied at pass 0, so it cannot move pass-0 logits."""

        def __init__(self, cfg, hidden):
            super().__init__()
            self.scale = cfg.pass_emb_scale
            self.emb = nn.Embedding(max(cfg.t_max - 1, 1), hidden)
            nn.init.zeros_(self.emb.weight)  # T=1 parity depends on this being a true no-op at init

        def forward(self, t):
            if t == 0:
                return None
            idx = torch.tensor(t - 1, device=self.emb.weight.device)
            return self.emb(idx) * self.scale

    class HaltingHead(nn.Module):
        """Reads the collapsed core exit state; no need to run the next pass to decide."""

        def __init__(self, hidden):
            super().__init__()
            self.proj = nn.Linear(hidden, 1)
            nn.init.zeros_(self.proj.weight)
            nn.init.constant_(self.proj.bias, -2.0)  # starts at p ~0.12: keep looping, let data move it

        def forward(self, h):
            return torch.sigmoid(self.proj(h).squeeze(-1))

    class LoRALinear(nn.Module):
        """Drop-in replacement for a frozen nn.Linear with a low-rank delta that can be switched off.

        Written by hand instead of using peft: the adapter must be OFF for pass 0 and ON for pass >= 1
        on the *same* module, and `layers_to_transform` behaves differently across peft/transformers
        versions. A flag on our own module is one line and cannot drift.
        """

        def __init__(self, base, rank=16, alpha=32, dropout=0.05):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            in_f, out_f = base.in_features, base.out_features
            self.A = nn.Parameter(torch.zeros(rank, in_f))
            self.B = nn.Parameter(torch.zeros(out_f, rank))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.scale = alpha / rank
            self.drop = nn.Dropout(dropout)
            self.enabled = True

        def forward(self, x):
            out = self.base(x)
            if not self.enabled:
                return out
            return out + self.drop(self.B @ (self.A @ x.transpose(-1, -2))).transpose(-1, -2) * self.scale

        def extra_repr(self):
            return f"r={self.A.shape[0]}, scale={self.scale}, enabled={self.enabled}"

    def inject_lora(model, start, end, rank, alpha, dropout):
        """Wrap q/k/v/o and the MLP projections of layers [start, end) only. Returns the new modules."""
        made = []
        for i in range(start, end):
            layer = model.layers[i]
            for parent, attr in [(layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"),
                                 (layer.self_attn, "v_proj"), (layer.self_attn, "o_proj"),
                                 (layer.mlp, "gate_proj"), (layer.mlp, "up_proj"), (layer.mlp, "down_proj")]:
                cur = getattr(parent, attr, None)
                if isinstance(cur, nn.Linear):
                    new = LoRALinear(cur, rank, alpha, dropout)
                    setattr(parent, attr, new)
                    made.append(new)
        return made

    class LoopSidecar(nn.Module):
        def __init__(self, cfg, hidden):
            super().__init__()
            self.cfg = cfg
            self.gate = WorkspaceGate(cfg)
            self.pass_emb = PassEmbedding(cfg, hidden)
            self.halt = HaltingHead(hidden)

    class LoopedQwen3(nn.Module):
        """Frozen Qwen3 stack with a looped core. forward(depth=T) always runs exactly T passes;
        adaptive exit is decided by the caller from `info['halt_p']` (see `halt_probs`)."""

        def __init__(self, base, cfg, core_lora=True):
            super().__init__()
            self.cfg = cfg
            self.model = getattr(base, "model", base)
            self.lm_head = base.lm_head
            for p in self.parameters():
                p.requires_grad_(False)
            hidden = self.model.config.hidden_size
            self.sidecar = LoopSidecar(cfg, hidden)
            # The sidecar is a float32 island on purpose: the base may be fp16 (T4), and AdamW on
            # fp16 params is unstable. Weights stay fp32; the residual stream is upcast inside the
            # gate/halt and downcast on the way back, so pass-0 parity is preserved.
            try:
                self.sidecar.to(next(self.lm_head.parameters()).device)
            except StopIteration:
                pass
            self._sigs = {}
            self._lora = []
            self.grad_ckpt = False
            if core_lora:
                start, end = cfg.core_span
                self._lora = inject_lora(self.model, start, end, cfg.rank, cfg.lora_alpha, cfg.lora_dropout)
                for m in self._lora:
                    m.enabled = False
                self._co_lora = inject_lora(self.model, end, min(end + 2, cfg.n_layers), cfg.rank // 2,
                                            cfg.lora_alpha, cfg.lora_dropout)
                for m in self._co_lora:
                    m.enabled = False

        def set_loop_adapter(self, on):
            """OFF for pass 0 keeps one-pass behaviour identical to the base model."""
            for m in self._lora:
                m.enabled = on
            for m in getattr(self, "_co_lora", []):
                m.enabled = on

        def trainable_parameters(self):
            ps = list(self.sidecar.parameters())
            for m in self._lora + getattr(self, "_co_lora", []):
                ps += [m.A, m.B]
            return [p for p in ps if p.requires_grad]

        # -- core plumbing ----------------------------------------------------------------------
        def _kwargs(self, layer, layer_id):
            if layer_id not in self._sigs:
                self._sigs[layer_id] = set(inspect.signature(layer.forward).parameters)
            return self._sigs[layer_id]

        def _run_layer(self, layer, layer_id, h, **kw):
            allowed = self._kwargs(layer, layer_id)
            kwargs = {k: v for k, v in kw.items() if k in allowed}
            if getattr(self, "grad_ckpt", False) and self.training:
                from torch.utils.checkpoint import checkpoint
                return checkpoint(layer, h, use_reentrant=False, **kwargs)
            return layer(h, **kwargs)

        @staticmethod
        def _position_ids(attention_mask, b, L, dev, past_len=0):
            """Positions = cache_position, i.e. plain arange. This is what the base model uses: padding
            is handled by the mask, not by shifting RoPE. Verified by the left-padded parity test, which
            is the case that exposed a max|delta| of 22.2 against the real 1.7B."""
            return torch.arange(past_len, past_len + L, device=dev).unsqueeze(0).expand(b, L)

        def _make_mask(self, attention_mask, h, q_len, past_len=0, cache_position=None):
            """Additive mask (b, 1, q_len, past_len + q_len), built here instead of delegating to the
            model's private `_update_causal_mask`, whose signature moves between transformers versions.

            Two failures this encodes, both found by the left-padded parity test:
              - returning the bare 2D attention_mask lets every token attend to the future;
              - forgetting the padding term lets a real token attend to left-pad tokens (max|delta| 0.62).

            A fully-masked query row gets all-min values, which is what the base model produces too;
            those rows are excluded from the parity comparison rather than special-cased here.
            """
            b = h.shape[0]
            total = past_len + q_len
            mask = torch.zeros(b, 1, q_len, total, device=h.device, dtype=h.dtype)
            finfo = torch.finfo(h.dtype)
            if q_len > 1:
                future = torch.triu(torch.ones(q_len, q_len, device=h.device, dtype=torch.bool), diagonal=1)
                block = mask[:, :, :, past_len:]
                mask[:, :, :, past_len:] = block.masked_fill(future, finfo.min)
            if attention_mask is not None:
                am = attention_mask.to(torch.bool)
                if am.shape[1] < total:                      # left-pad not represented: extend with True
                    am = torch.cat([torch.ones(b, total - am.shape[1], dtype=torch.bool, device=am.device), am], 1)
                am = am[:, total - total:][:, -total:]
                mask = mask.masked_fill(~am[:, None, None, :], finfo.min)
            return mask

        def forward(self, input_ids, attention_mask=None, position_ids=None, depth=None, labels=None):
            m = self.model
            cfg = self.cfg
            T = depth or cfg.t_max
            b, L = input_ids.shape
            dev = input_ids.device
            use_cache = False

            h = m.embed_tokens(input_ids)
            if position_ids is None:
                position_ids = self._position_ids(attention_mask, b, L, dev)
            mask = self._make_mask(attention_mask, h, L, 0,
                                   cache_position=torch.arange(L, device=h.device))
            pos_emb = m.rotary_emb(h, position_ids) if hasattr(m, "rotary_emb") else None

            for i in range(0, cfg.prelude_end):
                h = self._run_layer(m.layers[i], i, h, attention_mask=mask, position_ids=position_ids,
                                    position_embeddings=pos_emb, use_cache=use_cache)

            h_anchor = h  # raw prelude exit state: the workspace anchor, never renormalised
            info = {"alpha": [], "halt_p": [], "core_hidden": []}
            h_cur = h
            want = h_cur.dtype
            for t in range(T):
                self.set_loop_adapter(t >= 1)
                if t == 0:
                    h_in = h_anchor                      # exactly the prelude exit state
                else:
                    a32 = self.sidecar.gate.alpha(t).float()
                    hp = h_cur.float()
                    rms_x = hp.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                    rms_a = h_anchor.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                    h_in = ((1.0 - a32) * h_anchor.float() + a32 * (hp * (rms_a / rms_x)))
                    h_in = (h_in + self.sidecar.pass_emb(t).float()).to(want)
                info["alpha"].append(float(self.sidecar.gate.alpha(t)))
                h_cur = h_in
                for i in range(cfg.prelude_end, cfg.core_end):
                    h_cur = self._run_layer(m.layers[i], i, h_cur, attention_mask=mask,
                                            position_ids=position_ids, position_embeddings=pos_emb,
                                            use_cache=use_cache)
                info["core_hidden"].append(h_cur)
                if t < T - 1:
                    info["halt_p"].append(self.sidecar.halt(m.norm(h_cur).float()))
            self.set_loop_adapter(False)

            self.set_loop_adapter(False)  # coda runs base-exact
            for i in range(cfg.core_end, cfg.n_layers):
                h_cur = self._run_layer(m.layers[i], i, h_cur, attention_mask=mask,
                                        position_ids=position_ids, position_embeddings=pos_emb,
                                        use_cache=use_cache)
            logits = self.lm_head(m.norm(h_cur))
            return logits, info

        # -- decode ---------------------------------------------------------------------------
        def generate_looped(self, input_ids, attention_mask=None, depth=3, max_new_tokens=512,
                            temperature=0.6, top_p=0.95, top_k=20, halt_tau=None, eos_id=None):
            """Looped decode with one KV slot per token, not one per pass.

            The cache is layer-indexed, so a decode step can append a candidate KV, then crop it back
            if a later pass should own that position instead. Only the last executed core pass commits
            its KV, so depth costs compute but not cache memory: a 1.7B model stays well inside one T4.

            Gate: `parity --decode` requires depth=1 greedy output to equal `base.generate` token for
            token before this path is used for any number. If it fails, eval falls back to the
            recompute path (`generate_recompute`), which is slower but obviously correct.
            """
            import torch as _t
            cfg = self.cfg
            m = self.model
            halt_tau = cfg.halt_tau if halt_tau is None else halt_tau
            b, L = input_ids.shape
            dev = input_ids.device
            cache = DynamicCache()
            ids = input_ids
            pos = 0
            generated = []

            for step in range(max_new_tokens):
                cur = ids if step == 0 else ids[:, -1:]
                n = cur.shape[1]
                cpos = _t.arange(pos, pos + n, device=dev)
                pos += n
                x = m.embed_tokens(cur)
                dmask = self._make_mask(None, x, n, pos - n, cache_position=cpos) if n > 1 else None
                pos_emb = m.rotary_emb(x, cpos.unsqueeze(0)) if hasattr(m, "rotary_emb") else None
                # q_len == 1 on every step but the first: every cached key is in the past, so the only
                # mask needed is the prefill's causal one. Single request, so no padding to model.
                for i in range(0, cfg.prelude_end):
                    x = self._run_layer(m.layers[i], i, x, attention_mask=dmask, position_ids=cpos.unsqueeze(0),
                                        past_key_value=cache, position_embeddings=pos_emb, use_cache=True,
                                        cache_position=cpos)
                h_anchor = x
                base_len = cache.get_seq_length()
                for t in range(depth):
                    self.set_loop_adapter(t >= 1)
                    if t == 0:
                        h_in = h_anchor
                    else:
                        a32 = self.sidecar.gate.alpha(t).float()
                        xf = x.float()
                        rms_x = xf.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                        rms_a = h_anchor.float().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                        h_in = (((1.0 - a32) * h_anchor.float() + a32 * (xf * (rms_a / rms_x)))
                                + self.sidecar.pass_emb(t).float()).to(x.dtype)
                    x = h_in
                    for i in range(cfg.prelude_end, cfg.core_end):
                        x = self._run_layer(m.layers[i], i, x, attention_mask=dmask,
                                            position_ids=cpos.unsqueeze(0), past_key_value=cache,
                                            position_embeddings=pos_emb, use_cache=True, cache_position=cpos)
                    if t < depth - 1:
                        stop = halt_tau > 0 and float(self.sidecar.halt(m.norm(x).float()).mean()) >= halt_tau
                        if stop:
                            break
                        self._crop(cache, base_len)  # this pass loses the slot to the next pass
                self.set_loop_adapter(False)
                for i in range(cfg.core_end, cfg.n_layers):
                    x = self._run_layer(m.layers[i], i, x, attention_mask=dmask,
                                        position_ids=cpos.unsqueeze(0), past_key_value=cache,
                                        position_embeddings=pos_emb, use_cache=True, cache_position=cpos)
                lg = self.lm_head(m.norm(x))[:, -1].float()
                if temperature and temperature > 0:
                    lg = lg / temperature
                    if top_k:
                        v, _ = _t.topk(lg, min(top_k, lg.size(-1)))
                        lg[lg < v[:, [-1]]] = float("-inf")
                    nxt = _t.multinomial(_t.softmax(lg, dim=-1), 1)
                else:
                    nxt = lg.argmax(-1, keepdim=True)
                ids = _t.cat([ids, nxt], dim=1)
                generated.append(nxt)
                if eos_id is not None and bool((nxt == eos_id).all()):
                    break
            return _t.cat(generated, dim=1) if generated else ids[:, 0:0]

        @staticmethod
        def _crop(cache, length):
            if hasattr(cache, "crop"):
                cache.crop(length)
                return
            for layer in cache.layers:
                for attr in ("keys", "values"):
                    v = getattr(layer, attr, None)
                    if v is not None:
                        setattr(layer, attr, v[..., :length, :])

        def generate_recompute(self, input_ids, depth=3, max_new_tokens=512, temperature=0.6,
                               top_k=20, eos_id=None):
            """Fallback: no cache, full recompute each token. Obviously correct, O(L) per token."""
            import torch as _t
            ids = input_ids
            generated = []
            for _ in range(max_new_tokens):
                logits, _info = self.forward(ids, depth=depth)
                lg = logits[:, -1].float() / (temperature or 1.0)
                if top_k:
                    v, _i = _t.topk(lg, min(top_k, lg.size(-1)))
                    lg[lg < v[:, [-1]]] = float("-inf")
                nxt = _t.multinomial(_t.softmax(lg, dim=-1), 1) if temperature else lg.argmax(-1, keepdim=True)
                ids = _t.cat([ids, nxt], dim=1)
                generated.append(nxt)
                if eos_id is not None and bool((nxt == eos_id).all()):
                    break
            return _t.cat(generated, dim=1) if generated else ids[:, 0:0]
