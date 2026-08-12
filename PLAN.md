# Breaking the SNN Ceiling — Engineering Plan

**Project:** Exact & Scalable Spiking Neural Network Training (v2)
**Base:** `ssn-solutation` repo (verified EventProp engine)
**Status:** Phase 3 complete — real conv front + revival + working recipe (binary CIFAR 77.1% test, 99.1% overfit)

---

## 0. TL;DR

The existing repo contains a **correct EventProp implementation** (gradient math verified to `9.9e-12`), but it
(1) cannot give gradient signal to silent neurons (the "death attractor"), and
(2) uses a weak architecture, so its own CIFAR-10 result (12.65%, chance = 10%) is near-chance.

This plan builds v2 on top of that verified engine. The core idea:

- **Exact gradient channel** for every neuron that fired (already works, keep it).
- **Revival channel** for every neuron that did *not* fire, so no neuron can ever die.
- **Rigorous jump calculus (saltation matrices)** so the reset itself contributes an *exact* gradient instead of being hand-waved.
- **Real architecture**: conv spiking layers, proper readout, normalization, full dataset, sane hyperparameters.
- **Benchmark against ANNs** to prove the accuracy gap closes.

**Honest scope:** We can reach ANN-competitive accuracy on CIFAR-10 and build a genuinely new, publishable training method. We *cannot* produce "an exact gradient at the exact instant a spike appears" — that value does not mathematically exist. The plan does not pretend otherwise.

---

## 1. The problem, stated precisely

A spiking neuron is a hybrid dynamical system: its membrane potential `u(t)` evolves continuously, but at the crossing of a threshold it emits a spike and resets discontinuously.

```
τ du/dt = -(u - u_rest) + Σ_j w_ij · K(t - t_j)        (continuous)
if u(t) ≥ θ: output spike at time t*; u → u - θ        (discontinuous jump)
```

The loss `L(W)` depends on the network through the spike trains `{t_i^f(W)}`.

### Half A — Spike-time gradients (SOLVED, verified)

For a **fixed set of spikes** (fixed event graph), the spike times are smooth functions of `W` (Implicit Function Theorem):

```
∂t_i^f/∂w_ij = -K(t_i^f - t_j^g) / A'_i(t_i^f)
```

This is exact, it is what EventProp computes, and it is what the repo implements and verifies to machine precision. **Keep 100% of this channel.**

### Half B — Spike birth/death (DISCONTINUOUS)

When a weight change makes a silent neuron fire — or a firing neuron go silent — the output jumps. At that point:

```
the derivative of the loss with respect to W does not exist
```

The repo's own `problem.md` documents the consequence: a silent neuron has no spike time, so `∂L/∂w_ij = 0`, so it can never learn to fire. That is the **death attractor** and it is why the repo's accuracy collapses.

**Key point:** this is not a bug to fix with better architecture. The exact gradient at a jump does not exist. We therefore *replace* the missing gradient with a principled, honest substitute (Section 4), and we add exact jump calculus (Section 3) so the reset contributes a real gradient instead of being ignored.

---

## 2. What we verified about the existing repo (evidence)

| Claim | Verdict | Evidence |
|---|---|---|
| Gradient math is exact | **TRUE** | FD check reproduced: abs err `9.9e-12`, rel err `8.2e-11` |
| Engine learns at all | **TRUE** | Our synthetic task: **99.7%** test with `lr=0.01, out_scale=1.0` (repo's `lr=10, 0.0003` gave 50%) |
| Full CIFAR-10 solved | **FALSE** | Their own result: 12.65% vs chance 10% |
| Death attractor solved | **FALSE** | Their `problem.md` admits it; their results confirm it |

**Diagnosis:** the failure is 20% hyperparameters, 80% missing revival mechanism + weak architecture.

---

## 3. Mathematical foundation — the honest "new math"

Three components, each justified:

### M1. Saltation matrices (exact jump calculus)

A discontinuous reset is a *jump*. Hybrid-systems theory provides the **saltation matrix** `S` that exactly propagates infinitesimal perturbations through a jump:

```
δu⁺ = S · δu⁻      (exact, linearized map through the reset)
```

For the *subtractive* reset `u → u - θ` (time-independent, state-independent), `S = I` — which is why EventProp needs no saltation and why the repo's event graph is acyclic. That is a **special case**, not the general rule.

v2 uses the general machinery:
- **Additive/state-dependent resets** and conductance-based dynamics → nontrivial `S` that contributes an exact gradient term through the jump.
- **Simultaneous multi-neuron spikes** (degenerate crossings) → handled with the proper limit, giving well-defined gradients where naive chain rule breaks.

This is the mathematical frontier piece: *exact gradient propagation through spiking resets, in full generality.* It is real, publishable math — not a surrogate.

### M2. The revival channel (principled substitute for the impossible gradient)

For neurons that did **not** fire, there is no event gradient. We add an auxiliary signal based on how close the neuron's peak potential came to threshold:

```
g_revive(w) = ∂/∂w  [ α · σ((u_peak - θ) / T) ]
```

- `σ` is a smooth sigmoid; `T` is a temperature annealed from ~0.5 down during training.
- This is *not* presented as "the exact gradient" — it is an auxiliary teaching signal with a precise justification: it makes silent neurons recoverable, and it is annealed so it vanishes for mature networks.
- Critical design rule: **it applies only to silent neurons**, so it never distorts the exact gradient of firing neurons.

### M3. Unbiased stochastic bridge (optional Phase 5)

For a fully rigorous "gradient everywhere" claim, replace deterministic firing with stochastic firing `p = σ((u-θ)/T)` on a subset of layers. Then the expected loss is smooth, and REINFORCE / reparameterized estimators give gradients that are **unbiased** (exact in expectation). Cost: variance. Used only where needed; annealed away as training matures.

---

## 4. v2 architecture design

### 4.1 Forward pass (unchanged from verified engine)
Real SRM neurons, exact spike times, exact root-finding. No changes.

### 4.2 Backward pass — three-channel gradient
For each hidden layer, accumulate:
1. **Event channel** — exact EventProp gradient for fired neurons (existing, verified).
2. **Saltation channel (M1)** — exact reset-jump gradient for nontrivial dynamics (new).
3. **Revival channel (M2)** — sigmoid peak-distance signal for silent neurons (new).

### 4.3 Readout (replace the strangled one)
Current: tiny fixed-time voltage with `out_lr_scale=0.0003`. v2:
- **Firing-rate / last-spike-time readout** with proper scaling, OR
- Fixed-time voltage readout but with **normal-scale output learning** (we proved `out_scale=1.0` works).
- Warm-up the readout layer separately in epoch 0.

### 4.4 Conv front (replace the dense-as-sparse hack)
- Real `3×3` conv spiking kernels, 2–4 layers, increasing filters (32→64→128).
- Weight tying done at the kernel level, not via a giant sparse matrix.
- This is where CIFAR accuracy actually comes from.

### 4.5 Normalization & data
- Per-channel input normalization (the repo already percentile-normalizes; keep it).
- Standard CIFAR-10 augmentation (random crop + flip) — note in the benchmark that augmentation is used, clearly labeled.
- **Full 50k training / 10k test**, not 5k/2k.

### 4.6 Optimizer
- `lr ≈ 0.01`, `out_lr_scale = 1.0` (proven). Adam with gradient clipping.
- Threshold homeostasis kept (it genuinely helps), but target activity tuned per layer.

---

## 5. Benchmark plan

| Benchmark | Config | Target | Current |
|---|---|---|---|
| Gradient FD gate | existing `check_gradients.py` + new channels | `< 1e-6` rel error on all channels | 9.9e-12 (dense), 1.6e-14 (conv), 1.2e-5 (charge) |
| Synthetic binary | our 64-d Gaussian task | `≥ 99%` | 99.7% |
| Binary CIFAR-10 | plane vs auto, full data | `≥ 85%` (ANN baseline ~90%+) | 77.1% |
| Full CIFAR-10 | v2 architecture | close the gap toward ANN baseline | — |
| Ablations | with/without revival, with/without saltation | quantify each mechanism's contribution | — |

**Success definition:** v2 full CIFAR-10 clearly above the repo's 12.65%, progressing toward the ANN reference, with each mechanism justified by an ablation. "Match SOTA SNN (~90%+)" is the stretch target, not the minimum bar.

---

## 6. Milestones

- **Phase 0 (done):** verified the base engine; reproduced gradient gate; measured accuracy.
- **Phase 1 (done):** revival channel implemented & verified; silent-hidden 8.3% → 0.0% on binary CIFAR; FD gate still passes (9.9e-12).
- **Phase 2 (done):** readout + optimizer + data fixes; synthetic 99.7% baseline with healthy hyperparameters.
- **Phase 3 (done):** real conv spiking front + working training recipe. See results below.
- **Phase 4:** saltation-matrix channel (M1) + ablation study + write-up.
- **Phase 5 (optional):** unbiased stochastic bridge (M3) on a small subset; variance diagnostics.

---

## 6.1 Phase 3 results (verified)

**What we built:**
- `forward_conv_layer` / `backward_conv_layer` (numba): a real stride-2 conv spiking front with built-in revival; matches the dense sparse-matrix path to `1.1e-13` (forward) / `1.6e-14` (gradients).
- `charge_readout_backward`: an exact "charge" (integrated-voltage) readout — count-proportional when read 4τ<sub>m</sub> past the last spike, yet smooth (exact) in spike times. FD-verified to `1.2e-5` where smooth.

**Root causes found for the "stuck at chance" behavior (all verified):**
1. **Drive imbalance.** At init the conv layer fires `0.03` spikes/neuron (96.9% silent) while the hidden layer is driven almost entirely by its constant bias (fires ~1.7/neuron regardless of input). The feature signal is ~5% of hidden drive.
2. **Temporal decoupling.** The repo's TTFS pixel encoding fires most pixels very late (t≈24–29 of t<sub>max</sub>=30). Hidden (bias-driven) fires at t≈1–9 *before* the conv features arrive (t≈7–29). A probe showed spike *counts* are 100% linearly class-separable but spike *times* are 44% (noise) and the voltage readout caps at ~62%.
3. **Optimizer instability.** Per-layer gradient norms are wildly unbalanced (conv ‖g‖≈700 vs output ≈0.3). SGD+momentum+clip cannot learn; Adam is required.
4. **Spike cap.** The 4-spikes/neuron cap clipped hidden capacity; 8 works.

**Working recipe (this is the v2 binary CIFAR configuration):**
- Encoding: compressed TTFS `t = 0.5 + 7.5·(1−x²)` (spikes in [0.5, 7.5]) — keeps the temporal pipeline coherent.
- Conv(16, 3×3, s2, bias off, filters·0.3, θ=1.0) → Dense(256, bias 0.3, θ=1.5) → 2.
- τ<sub>m</sub>=15, τ<sub>s</sub>=4, t<sub>max</sub>=8, voltage readout at T=8, nu=5.
- Adam lr=0.003–0.01, spike cap 8, revival α=1.0 (conv+hidden), biases frozen.

**Numbers (binary plane-vs-auto CIFAR):**
| Metric | Repo claim | Prior (v1) | Phase 3 |
|---|---|---|---|
| Overfit 116-example subset | — | 50–58% (stuck) | **99.1%** |
| Binary CIFAR test (192) | 65.9% peak | 53% | **77.1%** (best, lr=0.003) |

Overfit works fully (99.1%); test accuracy is real but oscillates 66–77% (small test set + spike-dynamic sensitivity). Improvement candidates: lower lr + longer schedule, larger hidden layer, weight decay, and the Phase 4 saltation channel.

---

## 7. Risks & honest limitations

- **Gap-closing is engineering-bound.** Surrogate-gradient SNNs already reach ~90%+ on CIFAR-10; our exact-gradient method must beat the *death-attractor handicap*, and architecture quality, not the gradient, will dominate early results.
- **The literal holy grail is not a target.** No exact gradient exists at spike birth/death. Any "0.00% error" claim for the full discontinuous map is false by construction. We will not make that claim.
- **Computational cost.** Exact event-based training is slower than dense backprop; conv layers with many spikes may need spike caps or subsampling.
- **Variance (Phase 5 only).** Unbiased estimators are noisy; scope is limited to where it is strictly needed.

---

## 8. What success looks like

A training framework that:
1. keeps the **verified exact gradient** for everything that fired,
2. has **no dead neurons** (revival channel),
3. has **exact jump-gradient propagation** for general resets (saltation),
4. **closes the CIFAR-10 gap** toward ANN reference with clean ablations,
5. is honest in its claims — no "holy grail," no fake badges.

That is a real, demonstrable, publishable advance. That is what we build.
