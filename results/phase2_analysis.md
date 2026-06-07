# MSIA Phase 2 Results — Detailed Analysis

Date: 2026-06-06
Platform: Google Colab (T4 GPU)
Code: msia_poc_phase2.py (v2)
Reviewed by: Cogito (ChatGPT) + Claude Opus 4.6

---

## Experiment B: Training (Encoder Weakening)

### nl=0 (No encoder — KEY CONDITION)

| Model | params | seq_acc | mass | entropy | top1_acc |
|-------|-------:|---------|------|---------|----------|
| baseline | 142,760 | 0.665±0.117 | 0.421 | 1.398 | 0.588 |
| single | 111,784 | 0.488±0.052 | 0.452 | 1.370 | 0.595 |
| msia2 | 115,945 | 0.462±0.033 | 0.450 | 1.369 | 0.616 |
| **msia3** | **116,203** | **1.000±0.000** | **0.933** | **0.241** | **0.999** |
| msia3_sum | 116,203 | 0.618±0.348 | 0.237 | 2.175 | 0.799 |
| msia3_detach | 116,203 | 0.590±0.018 | 0.429 | 1.502 | 0.687 |

**Key findings:**
- msia3 achieves perfect seq_acc with fewer params than baseline (+258 from msia2)
- cascade_structure is the critical component (msia2→msia3: 0.462→1.000)
- Attention quality is qualitatively different: 93.3% mass on correct positions
- Phase 1b msia3 had mass=0.811, entropy=0.602; Phase 2 cascade improves to mass=0.933, entropy=0.241
- single/msia2 are worse than baseline — insufficient decomposition is harmful
- msia3_sum is unstable (σ=0.348; seed 1=0.993, seed 2=0.306)
- msia3_detach confirms structure gradient is necessary for content_gate learning

### nl=1

| Model | seq_acc | mass | entropy |
|-------|---------|------|---------|
| baseline | 0.999±0.001 | 0.661 | 1.045 |
| single | 0.996±0.000 | 0.635 | 0.977 |
| msia2 | 0.997±0.001 | 0.720 | 0.803 |
| **msia3** | **1.000±0.000** | **0.942** | **0.222** |
| msia3_sum | 0.993±0.006 | 0.256 | 2.140 |
| msia3_detach | 0.996±0.005 | 0.718 | 0.791 |

### nl=2

| Model | seq_acc | mass | entropy |
|-------|---------|------|---------|
| baseline | 0.999±0.002 | 0.721 | 0.879 |
| single | 0.996±0.005 | 0.675 | 0.903 |
| msia2 | 0.999±0.001 | 0.738 | 0.740 |
| **msia3** | **1.000±0.000** | **0.971** | **0.126** |
| msia3_sum | 1.000±0.000 | 0.247 | 2.199 |
| msia3_detach | 0.999±0.001 | 0.713 | 0.887 |

msia3 attention quality improves with depth (mass 0.933→0.942→0.971).
msia3_sum achieves high accuracy at nl=2 but attention stays diffuse — encoder does the work.

---

## Experiment A: Intervention (Causal Verification)

All models crash under mask_correct (seq_acc→0, tok_acc→~0.167≈chance).
This confirms attention is causally necessary universally but does not differentiate MSIA from baseline.

---

## Experiment C: OOD Generalization

### fixed_N (N stays at training value 5)

**seq_acc, mean over 3 seeds:**

| condition | baseline | msia2 | msia3 | msia3_detach |
|-----------|----------|-------|-------|--------------|
| nl=0 L=40 | 0.018 | 0.048 | 0.108 | **0.145** |
| nl=0 L=80 | 0.001 | 0.004 | 0.006 | **0.038** |
| nl=1 L=40 | 0.074 | 0.037 | **0.691** | 0.035 |
| nl=1 L=80 | 0.002 | 0.003 | **0.356** | 0.004 |
| nl=2 L=40 | 0.042 | 0.022 | **0.962** | 0.067 |
| nl=2 L=80 | 0.002 | 0.002 | **0.470** | 0.003 |

msia3 with depth achieves strong fixed_N generalization (96.2% at nl=2 L=40).

### proportional_N (N scales with length: N=10 for L=40, N=20 for L=80)

| condition | baseline | msia2 | msia3 | msia3_detach |
|-----------|----------|-------|-------|--------------|
| All combinations | 0.000 | 0.000 | **0.000** | 0.000 |

**Complete failure.** All models, all depths, all seeds: seq_acc = 0.

### Root cause (diagnosed by Cogito)

`mu_proj(query)` learns query-conditioned Gaussian centers during training
with Lq=6 (N+1 decode steps). At test time with N=10 or N=20, the model
encounters decode step indices it never saw, and mu_proj has no basis for
extrapolation.

Phase 1b's `tgt = arange(1, Lq+1)` naturally scaled with length.
Phase 2's pure learned projection lost this property.

---

## Verdict

1. **Success**: cascade + product achieves complete ID solution at nl=0
2. **Success**: sg(kv) removal strengthens the product claim (vs Phase 1b)
3. **Success**: detach ablation shows structure gradient is necessary
4. **Failure**: proportional_N OOD is dead
5. **Root cause**: mu_proj(query) cannot extrapolate beyond training decode steps

## Phase 2b Plan

Fix: `mu = arange(1, Lq+1) + tanh(mu_proj(query)) * BOUND`

- Ordinal prior restores length-scaling
- Bounded offset preserves content-sensitive flexibility
- No stop-gradient — Phase 2 showed gradient flow is beneficial
- Cascade structure retained — Phase 2 showed it improves attention quality
