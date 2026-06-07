# MSIA Phase 2b Results — Detailed Analysis

Date: 2026-06-07
Platform: RTX 5070 (local), CUDA 12.8, PyTorch 2.11
Code: msia_poc_phase2b.py (v2b)

---

## Change from Phase 2

Single modification to `_structure_surface`:

```python
# Phase 2:
mu = F.softplus(self.mu_proj(query)).squeeze(-1) + 1.0

# Phase 2b:
ordinal = torch.arange(1, Lq + 1, device=query.device, dtype=query.dtype)
offset = torch.tanh(self.mu_proj(query)).squeeze(-1) * MU_BOUND  # ±0.5
mu = ordinal.unsqueeze(0) + offset
```

Motivation: Phase 2's `mu_proj(query)` could not extrapolate beyond training
decode steps (Lq=6), causing total proportional_N OOD failure.

---

## Experiment B: Training (In-Distribution)

### nl=0 (No encoder — KEY CONDITION)

| Model | seq_acc | mass | entropy |
|-------|---------|------|---------|
| baseline | 0.665±0.117 | 0.421 | 1.398 |
| single | 0.488±0.052 | 0.452 | 1.370 |
| msia2 | 0.462±0.033 | 0.450 | 1.369 |
| **msia3** | **1.000±0.000** | **0.971** | **0.127** |
| msia3_sum | 0.894±0.022 | 0.220 | 2.384 |
| msia3_detach | 0.592±0.043 | 0.438 | 1.454 |

**Phase 2 → 2b comparison (msia3 nl=0):**

| Metric | Phase 2 | Phase 2b |
|--------|---------|----------|
| seq_acc | 1.000 | 1.000 |
| mass | 0.933 | **0.971** |
| entropy | 0.241 | **0.127** |

ID performance preserved; attention is even sharper with the ordinal prior.

**msia3_sum stabilization:** Phase 2 had σ=0.348 (seeds: 0.554, 0.993, 0.306).
Phase 2b: σ=0.022 (seeds: 0.908, 0.869, 0.905). Ordinal prior benefits sum too.

### nl=1

| Model | seq_acc | mass | entropy |
|-------|---------|------|---------|
| baseline | 0.999±0.001 | 0.672 | 1.014 |
| msia3 | 0.999±0.001 | 0.749 | 0.490 |
| msia3_sum | 1.000±0.000 | 0.229 | 2.130 |

### nl=2

| Model | seq_acc | mass | entropy |
|-------|---------|------|---------|
| baseline | 0.999±0.002 | 0.713 | 0.895 |
| msia3 | 0.997±0.005 | 0.763 | 0.504 |
| msia3_sum | 0.998±0.004 | 0.238 | 2.086 |

Note: Phase 2 msia3 had mass=0.942/0.971 at nl=1/2. Phase 2b drops to
0.749/0.763. The ordinal prior constrains the structure surface, which
reduces attention sharpness at higher nl while preserving accuracy.

---

## Experiment C: OOD Generalization

### The critical test: proportional_N

**Phase 2: ALL ZERO. Phase 2b recovery (msia3 only, seq_acc):**

| condition | Phase 2 | Phase 2b | seeds |
|-----------|---------|----------|-------|
| nl=0 L=40 N=10 | 0.000 | **0.337** | 0.525, 0.000, 0.486 |
| nl=0 L=80 N=20 | 0.000 | **0.092** | 0.138, 0.000, 0.140 |
| nl=1 L=40 N=10 | 0.000 | 0.055 | 0.125, 0.000, 0.041 |
| nl=1 L=80 N=20 | 0.000 | 0.000 | 0.000, 0.000, 0.000 |
| nl=2 L=40 N=10 | 0.000 | **0.611** | 0.858, 0.974, 0.000 |
| nl=2 L=80 N=20 | 0.000 | **0.262** | 0.787, 0.000, 0.000 |

**Key observations:**
1. msia3 is the ONLY model that recovers. msia3_sum, msia3_detach, baseline all remain 0.000.
2. Recovery is seed-unstable: one seed often fails completely (0.000) while others succeed.
3. nl=2 L=40 is the strongest recovery point (0.611 mean, with 2/3 seeds >0.85).
4. nl=1 is paradoxically weaker than nl=0 and nl=2 for proportional_N.

### fixed_N (for comparison)

| condition | Phase 2 | Phase 2b |
|-----------|---------|----------|
| msia3 nl=0 L=40 | 0.108 | 0.068 |
| msia3 nl=2 L=40 | 0.962 | 0.688 |
| msia3 nl=2 L=80 | 0.470 | **0.668** |

fixed_N OOD drops at nl=0 and nl=2 L=40 compared to Phase 2.
However, nl=2 L=80 improves significantly (0.470→0.668).
This also has high seed variance (seeds: 1.000, 1.000, 0.004).

---

## Experiment A: Intervention

Same as Phase 2: all models crash under mask_correct (seq_acc→0).
Attention remains causally necessary. No MSIA-specific differentiation.

---

## Verdict

### Successes
1. **proportional_N OOD recovered from zero.** The ordinal prior fix works.
2. **ID performance preserved.** msia3 nl=0 stays at perfect 1.000.
3. **Attention quality improved.** mass 0.933→0.971, entropy 0.241→0.127 at nl=0.
4. **msia3_sum stabilized.** Variance collapsed from σ=0.348 to σ=0.022.

### Concerns
1. **Seed instability in OOD.** 1/3 seeds consistently fails (seq_acc=0).
2. **Only msia3 (product, attached) benefits.** msia3_sum and msia3_detach stay at 0.
3. **fixed_N OOD regression at some conditions.** nl=2 L=40 fixed_N drops 0.962→0.688.
4. **nl=1 proportional_N is weaker than nl=0.** Unclear why.

### Assessment
The ordinal prior is the right direction but not yet a complete solution.
The seed instability suggests the bounded offset (MU_BOUND=0.5) may need
tuning, or the training procedure needs more steps/warmup to consistently
find the generalizing solution.
