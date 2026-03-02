# PAST-TIDE: Prototype-Anchored Statement Tuning with Topic-Invariant Normalization for Stance Detection

[![Paper](https://img.shields.io/badge/Paper-LREC--COLING%202026-blue)](https://lrec2026.info/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)

> **The Blackwell Collective at StanceNakba 2026**  
> *Md. Shakhoyat Rahman Shujon, MD Jahid Hasan Jim, Md. Milon Islam*

Official implementation of our system paper at the **StanceNakba 2026 Shared Task** (NakbaNLP Workshop @ LREC-COLING 2026).

---

## Overview

PAST-TIDE is a unified stance detection system that reformulates classification as **cloze-style masked language modeling** via *statement tuning*, achieving **0.79 macro-F1** on both subtasks with a single architecture.

### Key Innovations

| Component | What it does | Why it matters |
|---|---|---|
| **Statement Tuning** | Reformulates stance as `[MASK]` prediction with verbalizer mapping | Reuses the pre-trained MLM head — zero new classifier parameters, closes the pre-training/fine-tuning gap |
| **Prototypical Contrastive Learning (PCL)** | Contrasts samples against K=3 learnable class prototypes | Stable contrastive gradients at any batch size (no in-batch negatives) |
| **Topic-Conditional LayerNorm (T-CLN)** | Generates normalization γ/β from topic embeddings | Produces topic-invariant representations for cross-topic transfer (Subtask B) |
| **R-Drop** | Symmetric KL-divergence between two dropout-masked forward passes | Regularization for low-resource overfitting prevention |

### Architecture

```
Input: [CLS] text [SEP] Regarding {target}, this author's stance is [MASK]. [SEP]
                                         │
                                  ┌──────┴──────┐
                                  │  mDeBERTa   │
                                  │  v3-base    │
                                  │  (280M)     │
                                  └──────┬──────┘
                                         │
                              ┌──────────┤ (optional)
                              │    ┌─────┴─────┐
                              │    │   T-CLN   │ ← Topic Embedding
                              │    │(Subtask B)│
                              │    └─────┬─────┘
                              │          │
                        ┌─────┴────┐ ┌───┴───┐
                        │ MLM Head │ │  PCL  │
                        │(pre-trn) │ │K=3 pr.│
                        └─────┬────┘ └───┬───┘
                              │          │
                        ┌─────┴────┐     │
                        │Verbalizer│     │
                        └─────┬────┘     │
                              │          │
                    L_focal ──┘    L_PCL─┘  + L_RDrop
```

---

## Results

| System | Subtask A (EN) | Subtask B (AR) |
|---|:---:|:---:|
| PAST-TIDE | **0.79** | **0.79** |

**Parameter efficiency**: Only **2,304 new parameters** (PCL prototypes) for Subtask A. The MLM head + verbalizer add zero parameters.

---

## Installation

```bash
git clone https://github.com/Shakhoyat/PAST-TIDE.git
cd PAST-TIDE
pip install -r requirements.txt
```

### Requirements

- Python ≥ 3.8
- PyTorch ≥ 2.0
- Transformers ≥ 4.30
- CUDA-compatible GPU (tested on NVIDIA T4 16GB)

---

## Usage

### Training

The system uses 5-fold stratified cross-validation with two-stage training (frozen backbone → LLRD unfreezing).

**Subtask A (English stance detection):**
```bash
python src/train.py \
    --data_dir /path/to/stancenakba/ \
    --task A \
    --output_dir checkpoints/subtask_a \
    --num_epochs 10 \
    --num_folds 5
```

**Subtask B (Arabic cross-topic stance detection):**
```bash
python src/train.py \
    --data_dir /path/to/stancenakba/ \
    --task B \
    --output_dir checkpoints/subtask_b \
    --num_epochs 10 \
    --num_folds 5
```

> **Note:** T-CLN is automatically enabled for Subtask B. Back-translation augmentation (EN↔DE for A, AR↔EN for B) runs by default. Use `--no_backtrans` to disable.

### Inference

```bash
python src/inference.py \
    --data_dir /path/to/stancenakba/ \
    --task A \
    --checkpoint_dir checkpoints/subtask_a \
    --output_path submission_a.csv \
    --strategy prob_avg
```

Ensemble strategies: `prob_avg` (default, averages class probabilities) or `majority_vote`.

---

## Project Structure

```
PAST-TIDE/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py            # All hyperparameters and label mappings
│   ├── model.py             # PAST-TIDE model (Statement Tuning + PCL + T-CLN)
│   ├── train.py             # K-fold training with R-Drop and back-translation
│   ├── inference.py         # Ensemble inference across K-fold checkpoints
│   └── modules/
│       ├── __init__.py
│       ├── pcl.py           # Prototypical Contrastive Learning head
│       ├── t_cln.py         # Topic-Conditional Layer Normalization
│       └── losses.py        # Focal Loss + R-Drop Loss
└── notebooks/
    ├── subtask_a.ipynb      # Kaggle notebook for Subtask A
    └── subtask_b.ipynb      # Kaggle notebook for Subtask B
```

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Backbone | mDeBERTa-v3-base (280M) |
| Max sequence length | 256 |
| Effective batch size | 8 × 4 = 32 |
| Learning rate (backbone) | 2 × 10⁻⁵ |
| Head LR multiplier | 5× |
| LLRD decay | 0.95 per layer |
| Focal loss γ | 2.0 |
| Label smoothing | 0.1 |
| PCL temperature τ | 0.1 |
| PCL weight λ_PCL | 0.1 |
| R-Drop weight λ_RDrop | 1.0 |
| T-CLN topic dim | 64 |
| Freeze epochs (Stage 1) | 2 |
| Total epochs | 10 |
| Early stopping patience | 3 |
| K-fold splits | 5 |

---

## Training Details

- **Hardware**: Dual NVIDIA T4 GPUs (2×16 GB), Kaggle free tier
- **Training time**: ~3 hours for 5-fold CV
- **Mixed precision**: FP16 with gradient checkpointing
- **Augmentation**: Back-translation via [Helsinki-NLP/opus-mt](https://huggingface.co/Helsinki-NLP) models

### Two-Stage Training Strategy

1. **Stage 1** (epochs 0–1): Encoder and MLM head frozen. Only PCL prototypes and T-CLN parameters are updated.
2. **Stage 2** (epochs 2–9): All parameters unfrozen with layer-wise learning rate decay (LLRD, factor 0.95/layer).

### Loss Function

```
L = L_focal + 0.1 · L_PCL + 1.0 · L_RDrop
```

---

## Citation

If you use this code, please cite our paper:

```bibtex
@inproceedings{shujon-etal-2026-blackwell-stancenakba,
    title     = "{T}he {B}lackwell {C}ollective at {S}tance{N}akba 2026:
                 {PAST}-{TIDE} -- Prototype-Anchored Statement Tuning with
                 Topic-Invariant Normalization for Stance Detection",
    author    = "Shujon, Md. Shakhoyat Rahman and
                 Jim, MD Jahid Hasan and
                 Islam, Md. Milon",
    booktitle = "Proceedings of the 15th International Conference on
                 Language Resources and Evaluation (LREC'26)",
    month     = may,
    year      = "2026",
    address   = "Palma, Spain",
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

We thank the StanceNakba 2026 Shared Task organizers for providing the datasets and evaluation infrastructure. All experiments were conducted on Kaggle's free GPU tier.
