# Optimizer geometry and plasticity — a small, compute-light study

Notes from a compute-limited study of what pretraining **optimizers** do *beyond* lowering
loss — specifically, the **plasticity** (future learnability) they leave behind, and how the
update *geometry* (Adam's diagonal preconditioning vs Muon's spectral orthogonalization)
shapes the representation. Everything here runs on a single GPU (or a laptop, for the theory
check). Findings are labeled by how solid they are — proved, empirical, or conjecture.

## Setup

Optimizers are steepest descent under different norms (Bernstein & Newhouse): SGD → Euclidean,
Adam → coordinate/ℓ∞ (`sign`-like), Muon → spectral (orthogonalized update `UVᵀ`). A natural
question is whether that geometry choice, at matched update magnitude, changes a model's
*future* learnability — the quantity that governs whether a model can keep improving.

## Findings

**(1) [proved, numerically verified] Weight-space orthogonality is not function-space plasticity.**
For a linear layer with activation covariance `C = E[xxᵀ]`, an update `dW` changes outputs with
covariance `dW C dWᵀ`; the operator the rest of the network sees is `B = dW·C^{1/2}`. For an
orthogonalized (Muon) update `dW = UVᵀ` (all singular values 1),

```
eig(B Bᵀ) = eig(Vᵀ C V) = eig(C)   ⇒   σ(dW·C^{1/2}) = σ(C^{1/2}).
```

So the update's *own* spectrum is perfectly flat, yet the update the network actually
experiences carries the **activation-covariance spectrum**. The weight-update spectrum is an
insufficient statistic for function-space change — Muon's flat singular values say nothing about
plasticity on their own; the activation geometry does. Verified to machine precision (square
case exact; rectangular via Cauchy interlacing) in `checks/verify_theory.py`.

**(2) [empirical] The optimizer-preconditioned tangent kernel does not beat plain representation rank at predicting plasticity.**
The natural "optimizer-aware" object is the preconditioned tangent kernel `K^Φ = J Φ Jᵀ`
(Φ = the optimizer's preconditioner; one-step probe-loss drop `= −η·rᵀ K^Φ r`, also verified in
`checks/verify_theory.py`). Across a few hundred checkpoints, `erank(K^Φ)` predicted a
checkpoint's future learnability **no better than** plain representation stable rank. Plasticity
here looks like a representation-rank phenomenon, and the optimizer reweighting `Φ` adds no
predictive power over the activation representation itself.

**(3) [conjecture — open] Optimizer geometry may set the per-round contraction under recursive self-training.**
Recursive self-training (training on a model's own samples) acts like a per-round spectral
contraction of the representation. A natural conjecture is that the optimizer's implicit bias
sets *which directions* survive and *how fast* they contract — i.e. optimizer choice is an
inductive-bias decision about how many rounds of self-improvement a model can sustain, not just
how fast it converges. **This is an open conjecture, not a result** — cleanly testing it needs a
non-degenerate model and more compute than a single GPU affords, and the sign is genuinely
uncertain (the literature leans toward isotropic updates *preserving* representation structure).

## Run the theory check

```
python checks/verify_theory.py
```
Pure NumPy, seconds on a laptop. Prints PASS/FAIL with numeric residuals for the (1) separation
identity and the (2) `K^Φ` one-step-loss identity.

## Status

Preliminary and compute-limited. (1) and (2) are solid; (3) is an open question. Feedback and
collaboration on (3) — especially anyone with the compute to test it at scale — welcome.
