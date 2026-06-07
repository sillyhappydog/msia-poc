# msia-poc

[![DOI](https://zenodo.org/badge/1218734290.svg)](https://doi.org/10.5281/zenodo.19774936)

**Attention weights as the product of multiple scoring surfaces.**

PoC demonstrating that elementwise multiplication of learned attention scores produces sharp, causally necessary focus — without encoder layers — where standard softmax attention fails.

## What is MSIA?

Multi-Surface Intersection Attention (MSIA) replaces the standard attention scoring function with the **elementwise product of multiple learned surfaces**:

```
Standard:  α = softmax(QKᵀ / √d)
MSIA:      α = normalize(∏ᵢ σ(Sᵢ(Q, K)))
```

Where each surface `Sᵢ` is a learned scoring function. The product is the MSIA contribution: it composes multiple conditions multiplicatively, so attention is high only where **all active surfaces agree**. Individual surfaces do not need to be novel; they can use established content, match, or structure mechanisms.

### Scope of novelty

The structure surface should be read as a differentiable ordinal candidate-selection mechanism inspired by pointer networks, monotonic attention, and content/location addressing. The contribution is not the selection mechanism itself, but its role as one factor in MSIA's multiplicative surface composition.

## Task

**Selective copy**: given a source sequence of `(position, digit)` pairs and a target sequence of positions, copy the correct digit for each target position. This requires the model to locate the correct source position via cross-attention and read the digit value.

Training: `seq_len=20, n_targets=5, 3 seeds`. Models compared with `nl=0` (no encoder), `nl=1`, and `nl=2` encoder layers.

## Key Results (Phase 2b — latest)

### Experiment B: No Encoder (nl=0)

| Model | seq_acc | attn mass | entropy |
|-------|---------|-----------|---------|
| baseline | 0.665±0.117 | 0.421 | 1.398 |
| single | 0.488±0.052 | 0.452 | 1.370 |
| msia2 (2 surfaces) | 0.462±0.033 | 0.450 | 1.369 |
| **msia3 (3 surfaces)** | **1.000±0.000** | **0.971** | **0.127** |
| msia3_sum | 0.894±0.022 | 0.220 | 2.384 |
| msia3_detach | 0.592±0.043 | 0.438 | 1.454 |

msia3 achieves perfect accuracy with 97.1% of attention mass on correct positions, using fewer parameters than baseline. The cascade structure surface (S3 depends on content_gate output) is the critical component — removing it (msia2) drops accuracy below baseline.

### Experiment A: Causal Intervention

Masking attention at correct positions (mask_correct) at test time destroys performance across all models (seq_acc→0), confirming attention is causally necessary universally.

### Experiment C: OOD Generalization

Trained on L=20, N=5. Tested on longer sequences.

**proportional_N** (N scales with length — the harder, more realistic test):

| Condition | msia3 nl=0 | msia3 nl=2 | baseline |
|-----------|-----------|-----------|----------|
| L=40 N=10 | 0.337 | **0.611** | 0.000 |
| L=80 N=20 | 0.092 | **0.262** | 0.000 |

**fixed_N** (N stays at training value 5):

| Condition | msia3 nl=0 | msia3 nl=2 | baseline |
|-----------|-----------|-----------|----------|
| L=40 N=5 | 0.068 | **0.688** | 0.045 |
| L=80 N=5 | 0.001 | **0.668** | 0.002 |

Note: OOD results have high seed variance (see `results/phase2b_analysis.md`).

## Models

| Name | Attention scoring | Description |
|------|------------------|-------------|
| `baseline` | Standard cross-attention | softmax(QKᵀ/√d) |
| `single` | Single learned surface | σ(S₁) normalized |
| `msia2` | Product of 2 surfaces | σ(S₁) ⊙ σ(S₂) normalized |
| `msia3` | Product of 3 surfaces | σ(S₁) ⊙ σ(S₂) ⊙ σ(S₃) normalized |
| `msia3_sum` | Sum of 3 surfaces | (S₁ + S₂ + S₃) / 3, then softmax |
| `msia3_detach` | Product, gradient detached | S₃ receives no gradient from content_gate |

## Usage

```bash
# Requirements
pip install torch

# Phase 2b (latest — cascade structure + ordinal prior)
python msia_poc_phase2b.py --nl 0 --seeds 3 --save_checkpoint
python msia_poc_phase2b.py --nl 1 --seeds 3 --save_checkpoint
python msia_poc_phase2b.py --nl 2 --seeds 3 --save_checkpoint
python msia_poc_phase2b.py --experiment intervention --load_checkpoint checkpoints_v2b/
python msia_poc_phase2b.py --experiment ood --load_checkpoint checkpoints_v2b/ --eval_lengths 40,80
```

Tested with Python 3.13 and PyTorch 2.11 on NVIDIA RTX 5070 (CUDA 12.8).

## Related Work

- **Slot Attention** (Locatello et al., NeurIPS 2020): Uses competitive softmax assignment across slots for object-centric decomposition. MSIA differs structurally — it uses elementwise *product* (AND-gate) of scoring surfaces, not competitive *assignment* across slots. Slot Attention separates; MSIA intersects.

- **MCTF** (Lee et al., CVPR 2024): Uses product of multiple weight matrices for token *fusion*, not attention *scoring*. Same multiplicative math (∏ Wₖ^τₖ), different application point.

- **Pointer Networks** (Vinyals et al., NeurIPS 2015): Use attention as a pointer over input positions. MSIA's structure surface is compatible with this family of selection mechanisms; the distinction is that the pointer-like structure score is multiplied with separate content and match scores.

- **Monotonic attention / MoChA** (Raffel et al., ICML 2017; Chiu and Raffel, ICLR 2018): Use monotonic alignment mechanisms for sequence-to-sequence attention. The scan-style structure surface is best treated as a descendant of this monotonic/cumulative alignment idea, not as a standalone novelty claim.

- **Neural Turing Machines** (Graves et al., 2014): Combine content-based and location-based addressing. The MSIA framing uses related addressing ideas as surfaces inside a multiplicative attention score.

## Repository Structure

```
├── README.md
├── msia_poc_phase1b.py          # Phase 1b: independent scan surface
├── msia_poc_phase2.py           # Phase 2: cascade structure surface
├── msia_poc_phase2b.py          # Phase 2b: ordinal prior + bounded offset
├── msia_phase2_colab.ipynb      # Colab notebook (Phase 2)
├── msia_phase2b_colab.ipynb     # Colab notebook (Phase 2b)
├── results/
│   ├── phase1b_analysis.md      # Phase 1b analysis
│   ├── phase1b_*.json           # Phase 1b results
│   ├── phase2_analysis.md       # Phase 2 analysis
│   ├── phase2_*.json            # Phase 2 results
│   ├── phase2b_analysis.md      # Phase 2b analysis
│   └── phase2b_*.json           # Phase 2b results
└── LICENSE
```

## Phase History

| Phase | Key change | Result |
|-------|-----------|--------|
| 1b | Independent scan surface | msia3 nl=0 = 1.000, but scan_only also = 1.000 |
| 2 | Cascade structure (S3 depends on content_gate) | Eliminates scan_only ambiguity; proportional_N OOD = 0.000 |
| 2b | Ordinal prior + bounded offset for mu | Recovers proportional_N OOD (0.337–0.611); seed variance remains |

## License

CC BY-SA 4.0

## Author

Yu Michino (道野 遊)

## Citation

```
@misc{michino2026msia,
  title={Multi-Surface Intersection Attention: Proof of Concept},
  author={Michino, Yu},
  year={2026},
  url={https://github.com/sillyhappydog/msia-poc},
  doi={10.5281/zenodo.19774936}
}
```
