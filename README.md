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

Where each surface `Sᵢ` is an independent learned scoring function. The product acts as a logical AND — attention is high only where **all** surfaces agree.

## Task

**Selective copy**: given a source sequence of `(position, digit)` pairs and a target sequence of positions, copy the correct digit for each target position. This requires the model to locate the correct source position via cross-attention and read the digit value.

Training: `seq_len=20, n_targets=5, 3 seeds`. Models compared with `nl=0` (no encoder), `nl=1`, and `nl=2` encoder layers.

## Key Results

### Experiment B: No Encoder (nl=0)

| Model | seq_acc | attn mass | entropy |
|-------|---------|-----------|---------|
| baseline | 0.665±0.117 | 0.421 | 1.398 |
| single | 0.488±0.052 | 0.452 | 1.370 |
| msia2 (2 surfaces) | 0.462±0.033 | 0.450 | 1.369 |
| **msia3 (3 surfaces)** | **1.000±0.000** | **0.811** | **0.602** |
| msia3_sum | 0.522±0.423 | 0.268 | 1.882 |
| scan_only | 1.000±0.000 | 0.287 | 1.877 |

msia3 and scan_only both achieve 100% accuracy, but with opposite attention strategies: msia3 concentrates 81% of mass on correct positions (sharp focus), while scan_only distributes attention near-uniformly (broad scan).

### Experiment A: Causal Intervention

Masking attention at correct positions (mask_correct) at test time:

| Model | original | after mask | survival |
|-------|----------|------------|----------|
| msia3 | 0.999 | 0.050 | 5% |
| scan_only | 0.998 | 0.451 | 45% |
| baseline | 0.888 | 0.000 | 0% |

msia3's attention mass is **causally necessary** — not epiphenomenal.

### Experiment C: OOD Generalization

Trained on L=20, N=5. Tested on longer sequences:

| Condition | msia3 nl=0 | scan_only | baseline |
|-----------|-----------|-----------|----------|
| proportional_N L=40 | **0.621** | 0.301 | 0.000 |
| proportional_N L=80 | **0.128** | 0.065 | 0.000 |
| fixed_N L=40 | 0.190 | 0.151 | 0.022 |

When target density is preserved (proportional_N), msia3 generalizes to unseen sequence lengths — indicating it learns a relative structural pattern, not absolute position encoding.

## Models

| Name | Attention scoring | Description |
|------|------------------|-------------|
| `baseline` | Standard cross-attention | softmax(QKᵀ/√d) |
| `single` | Single learned surface | σ(S₁) normalized |
| `msia2` | Product of 2 surfaces | σ(S₁) ⊙ σ(S₂) normalized |
| `msia3` | Product of 3 surfaces | σ(S₁) ⊙ σ(S₂) ⊙ σ(S₃) normalized |
| `msia3_sum` | Sum of 3 surfaces | (S₁ + S₂ + S₃) / 3, then softmax |
| `scan_only` | Uniform attention | No learned scoring (1/L baseline) |

## Usage

```bash
# Requirements
pip install torch

# Run training experiments (nl=0, nl=1, nl=2)
python msia_poc_phase1b.py --experiment training --nl 0 --seeds 3
python msia_poc_phase1b.py --experiment training --nl 1 --seeds 3
python msia_poc_phase1b.py --experiment training --nl 2 --seeds 3

# Run intervention experiment (requires checkpoints from nl=2 training)
python msia_poc_phase1b.py --experiment intervention --seeds 3

# Run OOD generalization experiment
python msia_poc_phase1b.py --experiment ood --seeds 3
```

Tested with Python 3.11 and PyTorch 2.6 on NVIDIA RTX 5070 (CUDA). CPU execution is possible but slower.

## Related Work

- **Slot Attention** (Locatello et al., NeurIPS 2020): Uses competitive softmax assignment across slots for object-centric decomposition. MSIA differs structurally — it uses elementwise *product* (AND-gate) of scoring surfaces, not competitive *assignment* across slots. Slot Attention separates; MSIA intersects.

- **MCTF** (Lee et al., CVPR 2024): Uses product of multiple weight matrices for token *fusion*, not attention *scoring*. Same multiplicative math (∏ Wₖ^τₖ), different application point.

## Repository Structure

```
├── README.md
├── msia_poc_phase1b.py          # PoC implementation (~830 lines)
├── results/
│   ├── phase1b_analysis.md      # Detailed analysis
│   ├── phase1b_nl0.json         # Training results (no encoder)
│   ├── phase1b_nl1.json         # Training results (1 encoder layer)
│   ├── phase1b_nl2.json         # Training results (2 encoder layers)
│   ├── phase1b_intervention.json # Causal intervention results
│   └── phase1b_ood.json         # OOD generalization results
└── LICENSE
```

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
