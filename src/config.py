"""
TIDE v23 Configuration – PAST-TIDE
===================================
Prototype-Anchored Statement Tuning with Topic-Invariant Normalization.

Architecture (novelty for LREC-COLING 2026):
  1. mDeBERTa-v3-base backbone + pre-trained MLM head
  2. Statement Tuning: cloze-style [MASK] prediction with verbalizer
  3. Prototypical Contrastive Learning (PCL): learnable class prototypes
  4. Topic-Conditional Layer Normalization (T-CLN): for Subtask B
  5. R-Drop regularization: KL-divergence consistency across dropout masks

Removed from v22:
  - CDCM (actively destroyed discriminative signal)
  - SupCon (failed at batch_size=8)
  - NLI auxiliary head (same input/labels → no information gain)
  - TA attention (constant bias on fixed target = placebo)
  - Entity-swap augmentation (created contradictory labels)
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TIDEv23Config:
    # ── Backbone ─────────────────────────────────────────────────────
    model_name: str = "microsoft/mdeberta-v3-base"
    hidden_dim: int = 768

    # ── Task ─────────────────────────────────────────────────────────
    num_classes: int = 3
    max_seq_length: int = 256

    # ── Statement Tuning ─────────────────────────────────────────────
    # Input:  [CLS] text [SEP] template_with_[MASK] [SEP]
    # Output: verbalizer-mapped logits from MLM head at [MASK] position
    statement_template_a: str = (
        "Regarding the Israeli-Palestinian conflict, "
        "this author's stance is {mask}."
    )
    statement_template_b: str = (
        "Regarding {topic}, this author's stance is {mask}."
    )

    # Verbalizer: maps class indices → MLM vocabulary words
    # Subtask A:  0 = Pro-Palestine, 1 = Pro-Israel, 2 = Neutral
    # Subtask B:  0 = favor,         1 = against,    2 = neutral
    # Words chosen to be semantically distinct in mDeBERTa's MLM space
    verbalizer: Dict[int, List[str]] = field(default_factory=lambda: {
        0: ["support", "favor", "pro", "yes"],
        1: ["oppose", "against", "anti", "no"],
        2: ["neutral", "unclear", "none"],
    })

    # ── Prototypical Contrastive Learning (PCL) ──────────────────────
    # Replaces SupCon.  Works at batch_size=1 because contrastive
    # denominator sums over K=3 prototypes, not batch negatives.
    use_pcl: bool = True
    pcl_weight: float = 0.1         # λ_proto
    pcl_temperature: float = 0.1    # τ for cosine-similarity softmax

    # ── Topic-Conditional Layer Normalization (T-CLN) ────────────────
    # Subtask B only: dynamic γ, β from topic embeddings.
    # Addresses cross-topic distribution shift (politics ↔ humanitarian).
    use_t_cln: bool = False          # Enable only for Subtask B
    t_cln_topic_dim: int = 64        # learnable topic embedding dimension
    num_topics: int = 2              # 2 topics in Subtask B

    # ── R-Drop Regularization ────────────────────────────────────────
    # Two forward passes with different dropout masks;
    # KL-divergence between outputs smooths decision boundary.
    use_rdrop: bool = True
    rdrop_weight: float = 1.0        # λ_rdrop (standard from Liang et al.)

    # ── Training ─────────────────────────────────────────────────────
    learning_rate: float = 2e-5      # backbone LR (conservative)
    head_lr_multiplier: float = 5.0  # heads/prototypes/T-CLN = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    dropout: float = 0.1
    label_smoothing: float = 0.1

    # Focal loss
    use_focal_loss: bool = True
    focal_gamma: float = 2.0
    use_class_weights: bool = True

    # K-fold
    num_folds: int = 5
    num_epochs: int = 10
    patience: int = 3

    # Batch — same physical batch, PCL makes it viable
    per_gpu_batch_size: int = 8
    gradient_accumulation_steps: int = 4   # effective = 8 × 4 = 32

    # Memory
    gradient_checkpointing: bool = True
    mixed_precision: bool = True

    # 2-stage training (freeze backbone → unfreeze with LLRD)
    freeze_backbone_epochs: int = 2

    # LLRD (Layer-wise Learning Rate Decay)
    use_llrd: bool = True
    llrd_decay: float = 0.95

    # Back-translation augmentation (replaces entity-swap)
    use_back_translation: bool = True
    augment_ratio: float = 1.0       # 100% → double the dataset
    backtrans_pivot_lang: str = "de"  # pivot language (de for EN, en for AR)


# ── Label Maps ───────────────────────────────────────────────────────

SUBTASK_A_LABEL2ID: Dict[str, int] = {
    "Pro-Palestine": 0,
    "Pro-Israel": 1,
    "Neutral": 2,
}
SUBTASK_A_ID2LABEL: Dict[int, str] = {v: k for k, v in SUBTASK_A_LABEL2ID.items()}

SUBTASK_B_LABEL2ID: Dict[str, int] = {
    "favor": 0, "against": 1, "neither": 2,
    "pro": 0, "favour": 0, "neutral": 2,
}
SUBTASK_B_ID2LABEL: Dict[int, str] = {0: "pro", 1: "against", 2: "neutral"}

TARGET_A = "the Israeli-Palestinian conflict"

KAGGLE_PATHS = {
    "A_train": "Subtask_A/Subtask_A_train.csv",
    "A_val":   "Subtask_A/Subtask_A_val_noLabel.csv",
    "A_test":  "Subtask_A/Subtask_A_test_noLabel.csv",
    "B_train": "Subtask_B/Subtask_B_train.csv",
    "B_val":   "Subtask_B/Subtask_B_val_noLabel.csv",
    "B_test":  "Subtask_B/Subtask_B_test_noLabel.csv",
}

SUBTASK_B_TOPICS = [
    "التطبيع مع اسرائيل",
    "وجود اللاجئين والمهاجرين في الأردن",
]

SUBTASK_B_TOPIC2ID: Dict[str, int] = {t: i for i, t in enumerate(SUBTASK_B_TOPICS)}
