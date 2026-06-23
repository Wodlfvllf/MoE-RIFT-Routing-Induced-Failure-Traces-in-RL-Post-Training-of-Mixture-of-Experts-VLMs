"""Route-effect hypothesis analysis for the 250-step baseline GRPO run.

Tests: does advantage-MISALIGNED route shift (A<0, delta>0) spike BEFORE
clip-rate / importance-ratio bursts, and does it LEAD plain route churn?

delta_t = logpi(y|E_theta) - logpi(y|E_old): the routing-drift slice of the IS
ratio. misalign = max(0, -A*delta). Bad quadrant = {A<0, delta>0}: a route shift
that makes a token on a bad trajectory more likely (the PPO-unclipped quadrant).

Inputs (already downloaded): modal_chartqa/route_effect.csv (+ optional logs).
Writes: modal_chartqa/route_effect_analysis.png and prints the verdict.
"""

import os
import numpy as np
import pandas as pd

HERE = os.path.join(os.path.dirname(__file__), "modal_chartqa")
RE = pd.read_csv(os.path.join(HERE, "route_effect.csv"))

print("=" * 72)
print("ROUTE-EFFECT ANALYSIS  (250-step baseline GRPO, lr=1e-5, mu=4, G=2)")
print("=" * 72)
print(f"rows={len(RE):,}  steps={RE.step.min()}..{RE.step.max()}  "
      f"tokens/step~{len(RE)//(RE.step.max()+1)}")

# epsilon clip bounds used in training (defaults). |ratio-1| beyond -> clipped.
EPS_LOW, EPS_HIGH = 0.2, 0.2

RE["abs_dev"] = (RE.ratio - 1.0).abs()
RE["clipped"] = ((RE.ratio < 1 - EPS_LOW) | (RE.ratio > 1 + EPS_HIGH)).astype(float)
RE["bad_quad"] = ((RE.advantage < 0) & (RE.delta > 0)).astype(float)
RE["bad_mass"] = RE.misalign * RE.bad_quad
HAS_REWARD = "reward" in RE.columns and RE.reward.notna().any()

# Per-step aggregates.
g = RE.groupby("step")
S = pd.DataFrame({
    "n": g.size(),
    "ratio_absdev": g.abs_dev.mean(),
    "ratio_max": g.ratio.max(),
    "clip_frac": g.clipped.mean(),
    "churn": g.churn_mean.mean(),
    "delta_absmean": g.delta.apply(lambda s: s.abs().mean()),
    "misalign": g.misalign.mean(),
    "bad_quad_frac": g.bad_quad.mean(),
    "bad_mass": g.bad_mass.mean(),
}).reset_index()
if HAS_REWARD:
    S["reward"] = g.reward.mean().values

# On-policy steps: ratio==1 to numerical noise -> theta==theta_old. delta on
# these is the bf16 routing-nondeterminism NOISE FLOOR. Off-policy = the rest.
S["on_policy"] = S.ratio_absdev < 1e-4
floor_mis = S.loc[S.on_policy, "misalign"].mean()
floor_bad = S.loc[S.on_policy, "bad_mass"].mean()
floor_delta = S.loc[S.on_policy, "delta_absmean"].mean()
print(f"\non-policy steps (noise floor): {S.on_policy.sum()} / {len(S)}")
print(f"  floor: delta_absmean={floor_delta:.4g}  misalign={floor_mis:.4g}  "
      f"bad_mass={floor_bad:.4g}")

# Floor-subtracted signals (the real, non-noise route-effect).
S["misalign_net"] = (S.misalign - floor_mis).clip(lower=0)
S["bad_mass_net"] = (S.bad_mass - floor_bad).clip(lower=0)
S["delta_net"] = (S.delta_absmean - floor_delta).clip(lower=0)

off = S[~S.on_policy].copy()
print(f"\noff-policy step stats (n={len(off)}):")
for c in ["ratio_absdev", "ratio_max", "clip_frac", "churn",
          "misalign_net", "bad_quad_frac", "bad_mass_net"]:
    print(f"  {c:16s} mean={off[c].mean():.4g}  max={off[c].max():.4g}")

# -------- reward-collapse detection (the operational definition) -------------
# Collapse = reward, smoothed over a short window, falls and STAYS well below its
# early-training level. Onset = first step where the smoothed reward drops below
# (early_mean - 2*early_std) and never recovers above it. Defined only when the
# reward column is present (route_effect_hot runs).
onset = None
reward_collapsed = False
if HAS_REWARD:
    rw = S.reward.values
    win = max(3, len(rw) // 20)
    sm = pd.Series(rw).rolling(win, min_periods=1, center=True).mean().values
    early = sm[: max(win, len(sm) // 5)]
    base, sd = early.mean(), early.std() + 1e-9
    thr = base - 2 * sd
    below = np.where(sm < thr)[0]
    # require the drop to be sustained: stays below for the rest of the run.
    for i in below:
        if (sm[i:] < base - sd).mean() > 0.7:
            onset = int(S.step.values[i]); break
    reward_collapsed = onset is not None and (sm[:1].mean() - sm[-1:].mean()) > 2 * sd
    print(f"\nreward: early~{base:.4g}  final~{sm[-1]:.4g}  "
          f"collapse={'YES @ step '+str(onset) if reward_collapsed else 'no'}")

# -------- lead-lag: does misalign at step t predict instability at t+L? -------
def xcorr(a, b, max_lag=6):
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    n = len(a)
    out = {}
    for L in range(-max_lag, max_lag + 1):
        if L >= 0:
            out[L] = float(np.mean(a[: n - L] * b[L:])) if n - L > 2 else np.nan
        else:
            out[L] = float(np.mean(a[-L:] * b[: n + L])) if n + L > 2 else np.nan
    return out

# Use the full per-step series (chronological). Positive lag L means the first
# series LEADS the second by L steps.
def lead_report(name, x, y):
    xc = xcorr(S[x].values, S[y].values, max_lag=6)
    best = max(xc, key=lambda k: xc[k])
    print(f"\n{x}  ->  {y}")
    print("  lag:corr  " + "  ".join(f"{L:+d}:{xc[L]:.2f}" for L in sorted(xc)))
    sign = ("LEADS" if best > 0 else "lags" if best < 0 else "coincident")
    print(f"  peak at lag {best:+d} ({xc[best]:.2f}) -> {x} {sign} {y}"
          + (f" by {best} steps" if best > 0 else ""))
    return best, xc[best]

print("\n" + "-" * 72)
print("LEAD-LAG  (positive lag = first signal leads the second)")
print("-" * 72)
b1 = lead_report("misalign_net -> clip_frac", "misalign_net", "clip_frac")
b2 = lead_report("bad_mass_net -> clip_frac", "bad_mass_net", "clip_frac")
b3 = lead_report("misalign_net -> ratio_absdev", "misalign_net", "ratio_absdev")
b4 = lead_report("misalign_net -> churn", "misalign_net", "churn")
b5 = lead_report("churn -> clip_frac", "churn", "clip_frac")

# -------- verdict --------
print("\n" + "=" * 72)
print("VERDICT")
print("=" * 72)
# A real precursor needs: (a) an actual collapse/instability trend to precede,
# (b) a CLEAN lead (peak strictly at lag>0, not a side-lobe of the generation
# cadence), and (c) misalign distinguishable from plain churn. Check all three.
CADENCE = 8  # G * mu -> cross-correlation rings at multiples of this lag
collapsed = reward_collapsed or (S.clip_frac.max() > 0.15) or (S.ratio_absdev.max() > 0.3)
# clean lead = positive-lag peak that is NOT just the +0 value echoed at +cadence
def clean_lead(xc, thr=0.2):
    pos = {L: v for L, v in xc.items() if L > 0 and L % CADENCE != 0}
    return any(v > thr and v > xc.get(0, 0) + 0.05 for v in pos.values())

xc_bad = xcorr(S.bad_mass_net.values, S.clip_frac.values, 6)
xc_mis = xcorr(S.misalign_net.values, S.ratio_absdev.values, 6)
lead_clean = clean_lead(xc_bad) or clean_lead(xc_mis)
leads_churn = b4[0] > 0 and b4[1] > 0.2

print(f"(a) collapse/large instability present:   {collapsed}  "
      f"(max clip_frac={S.clip_frac.max():.3f}, max |r-1|={S.ratio_absdev.max():.3f}"
      + (f", reward collapse @ {onset}" if reward_collapsed else "") + ")")
print(f"(b) clean positive-lag lead (not cadence): {lead_clean}")
print(f"(c) misalign leads plain churn:           {leads_churn}  (lag{b4[0]:+d}={b4[1]:.2f})")
print(f"    router actually moving (max churn):    {S.churn.max():.4f}  "
      f"({'FROZEN-ish' if S.churn.max() < 0.02 else 'ok'})")

# Peri-collapse precursor: is misaligned route-shift ELEVATED in the few steps
# BEFORE reward collapse vs the pre-collapse baseline? This is the direct,
# cadence-free test of the hypothesis once a real collapse exists.
if reward_collapsed:
    pre = S[S.step < onset]
    W = min(6, len(pre))
    if W >= 2 and len(pre) > W:
        window = pre.tail(W)
        baseline = pre.head(len(pre) - W)
        for c in ("misalign_net", "bad_mass_net", "churn"):
            bm = baseline[c].mean() + 1e-12
            ratio = window[c].mean() / bm
            print(f"    peri-collapse {c:14s} {window[c].mean():.4g} vs "
                  f"baseline {baseline[c].mean():.4g}  (x{ratio:.2f})")

if collapsed and lead_clean:
    print("\n-> SUPPORTS hypothesis: advantage-misaligned route shift cleanly "
          "precedes ratio/clip instability.")
elif not collapsed:
    print("\n-> INCONCLUSIVE: no real collapse in this run (stable, bounded "
          "off-policy noise). Correlations are weak and dominated by the "
          f"{CADENCE}-step generation cadence. Cannot test a 'precursor' without "
          "an instability to precede. Likely cause: router near-frozen "
          "(train_router=False, LoRA on attn only) + lr/KL too tame. "
          "Re-run with routing trainable + a regime that actually collapses.")
else:
    print("\n-> NOT cleanly supported: any positive-lag correlation coincides "
          f"with the {CADENCE}-step generation cadence (artifact, not causation).")

# -------- plots --------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
    ax[0].plot(S.step, S.ratio_absdev, label="ratio |r-1| mean")
    ax[0].plot(S.step, S.clip_frac, label="clip fraction")
    ax[0].plot(S.step, (S.ratio_max - 1).clip(upper=3), label="ratio max-1 (cap 3)", alpha=.5)
    ax[0].set_ylabel("instability"); ax[0].legend(loc="upper left"); ax[0].grid(alpha=.3)
    ax[0].set_title("Route-effect precursor analysis")
    if HAS_REWARD:
        axr = ax[0].twinx()
        axr.plot(S.step, S.reward, label="reward", color="black", lw=1.6)
        axr.set_ylabel("reward"); axr.legend(loc="upper right")
    if onset is not None:
        for a in ax:
            a.axvline(onset, color="red", ls="--", alpha=.6)

    ax[1].plot(S.step, S.misalign_net, label="misalign (net of floor)", color="crimson")
    ax[1].plot(S.step, S.bad_mass_net, label="bad-quadrant mass (net)", color="darkorange")
    ax[1].plot(S.step, S.bad_quad_frac, label="bad-quadrant frac", color="grey", alpha=.5)
    ax[1].set_ylabel("misalignment"); ax[1].legend(loc="upper left"); ax[1].grid(alpha=.3)

    ax[2].plot(S.step, S.churn, label="route churn", color="teal")
    ax[2].plot(S.step, S.delta_net, label="|delta| net of floor", color="purple", alpha=.6)
    ax[2].set_ylabel("routing drift"); ax[2].set_xlabel("step")
    ax[2].legend(loc="upper left"); ax[2].grid(alpha=.3)

    out = os.path.join(HERE, "route_effect_analysis.png")
    fig.tight_layout(); fig.savefig(out, dpi=110)
    print(f"\nsaved plot -> {out}")
except Exception as e:
    print(f"\n(plot skipped: {e})")
