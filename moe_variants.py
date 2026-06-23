"""Router instrumentation for the MoE-RIFT experiment: a force-capable baseline
MoE forward plus the route-effect (delta_t) and load-balancing hooks the trainer
builds on.

`patch_moe_blocks(model, "baseline")` rebinds every MolmoE sparse-MoE block to a
faithful replica of its stock top-8 forward that routes through `_weights_for`,
so the route-effect probe / Pillar-H trust region can force old routes on it.
RouteForcer drives that forcing; RouterLogitProbe collects per-block router
logits for the load-balancing aux loss (router_load_balance_loss) and the
optional entropy/stability/margin regularizers (router_reg_losses).
"""

from __future__ import annotations

import contextlib
from types import MethodType
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Shared helpers (set/read by the trainer).
# ---------------------------------------------------------------------------
def is_moe_block(module: nn.Module) -> bool:
    """True for a MolmoE sparse-MoE block (robust to remote-code naming)."""
    return (
        hasattr(module, "experts")
        and hasattr(module, "gate")
        and isinstance(getattr(module, "gate", None), nn.Linear)
        and hasattr(module, "ff_norm")
    )


class RouteForcer:
    """Forces every MoE block to use a supplied old-route expert selection for
    one forward, for the route-effect (delta_t) counterfactual. Blocks are listed
    in module order (== layer order), matching RouteChurnTracker's convention, so
    `routes[i]` is applied to the i-th MoE block. Registers no hooks; it just sets
    and clears `block._rift_force` (read by _weights_for)."""

    def __init__(self, model: nn.Module) -> None:
        self.blocks = [m for _n, m in model.named_modules() if is_moe_block(m)]

    @contextlib.contextmanager
    def force(self, routes):
        # routes: (num_layers, B, L, k) long; -1 entries fall back to normal top-k.
        for blk, r in zip(self.blocks, routes):
            blk._rift_force = r
        try:
            yield
        finally:
            for blk in self.blocks:
                blk._rift_force = None


class RouterLogitProbe:
    """Forward-hook collector that captures, during one (grad-enabled) forward,
    each MoE block's final router logits plus any per-block scalar penalties the
    variant stashed (`_rift_softactive` for compute budget, `_rift_recon` for
    autoencoder routing). Used by the trainer to build the Pillar-E regularizers
    and the C4 / D1 loss terms. Capture is OFF unless `enabled`."""

    def __init__(self, model: nn.Module) -> None:
        self.enabled = False
        self.logits: List[torch.Tensor] = []
        self.softactive: List[torch.Tensor] = []
        self.recon: List[torch.Tensor] = []
        self.handles = []
        for _name, module in model.named_modules():
            if is_moe_block(module):
                self.handles.append(module.register_forward_hook(self._hook))

    def _hook(self, module, _inp, output):
        if not self.enabled:
            return
        if isinstance(output, (tuple, list)) and len(output) > 1:
            self.logits.append(output[1])
        sa = getattr(module, "_rift_softactive", None)
        if sa is not None:
            self.softactive.append(sa)
        rc = getattr(module, "_rift_recon", None)
        if rc is not None:
            self.recon.append(rc)

    def reset(self) -> None:
        self.logits, self.softactive, self.recon = [], [], []

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def router_reg_losses(
    logits_list: List[torch.Tensor],
    batch_size: int,
    entropy_coef: float = 0.0,
    stability_coef: float = 0.0,
    margin_coef: float = 0.0,
    margin_target: float = 0.1,
) -> Dict[str, torch.Tensor]:
    """Pillar-E regularizers from collected per-block router logits (each (N, E),
    N = B * L). Returns a dict of scalar loss terms (already coef-scaled).

    * entropy   (E2): -coef * mean_token_entropy  (penalises over-confidence)
    * stability (E1):  coef * mean ||p_t - p_{t-1}||^2 along the sequence
    * margin    (E3):  coef * mean relu(target - (logit_top1 - logit_top2))
    """
    out: Dict[str, torch.Tensor] = {}
    if not logits_list or (entropy_coef == 0 and stability_coef == 0 and margin_coef == 0):
        return out
    ent_acc = stab_acc = marg_acc = 0.0
    n = 0
    for logits in logits_list:
        lf = logits.float()
        p = F.softmax(lf, dim=-1)
        if entropy_coef:
            ent_acc = ent_acc + (-(p * torch.log(p + 1e-9)).sum(-1)).mean()
        if margin_coef:
            top2 = lf.topk(2, dim=-1).values
            marg_acc = marg_acc + F.relu(margin_target - (top2[:, 0] - top2[:, 1])).mean()
        if stability_coef:
            e = lf.size(-1)
            seq = p.reshape(batch_size, -1, e)
            if seq.size(1) > 1:
                stab_acc = stab_acc + ((seq[:, 1:] - seq[:, :-1]) ** 2).sum(-1).mean()
        n += 1
    if entropy_coef:
        out["router_reg/entropy"] = -entropy_coef * (ent_acc / n)
    if stability_coef:
        out["router_reg/stability"] = stability_coef * (stab_acc / n)
    if margin_coef:
        out["router_reg/margin"] = margin_coef * (marg_acc / n)
    return out


def router_load_balance_loss(
    logits_list: List[torch.Tensor], top_k: int
) -> Optional[torch.Tensor]:
    """Switch/Mixtral/OLMoE load-balancing aux loss from collected router logits.

    For each layer with logits (N, E): f_i = fraction of token-slots routed to
    expert i (top-k mask), P_i = mean softmax prob to expert i; layer loss is
    E * sum_i f_i * P_i (minimised when usage is uniform). Averaged over layers;
    the caller scales by router_aux_coef (OLMoE uses 0.01). This is exactly the
    regularizer practitioners add to keep a trained gate from collapsing.
    """
    if not logits_list:
        return None
    total = 0.0
    for logits in logits_list:
        probs = F.softmax(logits.float(), dim=-1)            # (N, E)
        e = probs.size(-1)
        _, sel = probs.topk(top_k, dim=-1)                   # (N, k)
        mask = F.one_hot(sel, e).float()                     # (N, k, E)
        tokens_per_expert = mask.mean(0)                     # (k, E)
        prob_per_expert = probs.mean(0)                      # (E,)
        total = total + (tokens_per_expert * prob_per_expert.unsqueeze(0)).sum() * e
    return total / len(logits_list)


# ---------------------------------------------------------------------------
# Low-level routing helpers (baseline forward + route-effect forcer).
# ---------------------------------------------------------------------------
def _topk_weights(logits: torch.Tensor, k: int):
    """(weights (N, E) float, probs (N, E)). weights hold the (non-renormalised)
    softmax prob at the top-k experts and 0 elsewhere -- exactly MolmoE's rule."""
    probs = F.softmax(logits.float(), dim=-1)
    tw, sel = probs.topk(k, dim=-1)
    weights = torch.zeros_like(probs).scatter_(-1, sel, tw)
    return weights, probs


def _weights_for(self, logits: torch.Tensor) -> torch.Tensor:
    """MolmoE top-k weight matrix, honoring a forced old-route selection if one
    is set on the block (the route-effect delta_t counterfactual). When
    `self._rift_force` (a (B, L, k) long tensor) is present, rows whose first
    forced index is >=0 use those experts (weighted by the CURRENT gate softmax,
    non-renormalised); rows with -1 (e.g. prompt tokens) fall back to normal
    top-k. With no force set this is identical to baseline routing."""
    force = getattr(self, "_rift_force", None)
    if force is None:
        w, _ = _topk_weights(logits, self.top_k)
        return w
    probs = F.softmax(logits.float(), dim=-1)
    tw, sel = probs.topk(self.top_k, dim=-1)
    w_norm = torch.zeros_like(probs).scatter_(-1, sel, tw)
    f = force.reshape(-1, force.size(-1))                 # (N, k_old)
    use = (f[:, 0] >= 0).unsqueeze(1)                     # (N, 1)
    fc = f.clamp_min(0)
    w_forced = torch.zeros_like(probs).scatter_(-1, fc, probs.gather(-1, fc))
    return torch.where(use, w_forced, w_norm)


def _combine(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Dense expert combination, identical in structure to MolmoE's loop:
    for each expert, run it on the tokens with non-zero weight and scatter-add
    the weighted output. `weights` is (N, E) float; 0 == not selected."""
    out = torch.zeros_like(x)
    for e in range(self.num_experts):
        idx = (weights[:, e] > 0).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        ye = self.experts[e](x.index_select(0, idx))
        w = weights.index_select(0, idx)[:, e].unsqueeze(1).to(out.dtype)
        out.index_add_(0, idx, ye * w)
    return out


def _reset_rift(self) -> None:
    """Clear the per-forward penalty stashes the RouterLogitProbe reads."""
    self._rift_softactive = None
    self._rift_recon = None


def _finish(self, out_flat, logits, B, L, H):
    return out_flat.reshape(B, L, H), logits


# ===========================================================================
# Pillar baseline
# ===========================================================================
def fwd_baseline(self, hidden_states):
    """Faithful replica of MolmoeSparseMoeBlock.forward (top-8, weighted avg),
    used when you want the probes/metrics on the stock architecture. Routes via
    _weights_for so the route-effect (delta_t) probe can force old routes here."""
    _reset_rift(self)
    h = self.ff_norm(hidden_states)
    B, L, H = h.shape
    x = h.reshape(-1, H)
    logits = self.gate(x)
    weights = _weights_for(self, logits)
    return _finish(self, _combine(self, x, weights), logits, B, L, H)


# ===========================================================================
# Registry + patcher
# ===========================================================================
class _Spec:
    __slots__ = ("forward", "build")

    def __init__(self, forward, build=None):
        self.forward = forward
        self.build = build


VARIANTS: Dict[str, _Spec] = {
    "baseline": _Spec(fwd_baseline),
}


def patch_moe_blocks(model: nn.Module, variant: str, **kwargs) -> int:
    """Rebind every MoE block's forward to `variant` (and attach its submodules).
    Returns the number of patched blocks. `variant='none'` is a no-op (keeps the
    stock remote-code forward). New submodules are created on each block's device
    /dtype and left trainable, so the HF optimizer (built later) picks them up."""
    if variant in (None, "none", ""):
        return 0
    if variant not in VARIANTS:
        raise ValueError(f"unknown moe_variant {variant!r}; options: {sorted(VARIANTS)}")
    spec = VARIANTS[variant]
    blocks = [m for _n, m in model.named_modules() if is_moe_block(m)]
    for blk in blocks:
        blk._rift_variant = variant
        if spec.build is not None:
            spec.build(blk, **kwargs)
        blk.forward = MethodType(spec.forward, blk)
    return len(blocks)
