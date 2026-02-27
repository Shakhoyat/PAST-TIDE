"""
TIDE v23 Training Script – PAST-TIDE
======================================
Statement Tuning + Prototypical Contrastive Learning + R-Drop + T-CLN.

Key differences from v22:
  ✓ Input formatted as cloze template with [MASK]
  ✓ Verbalizer-based classification via pre-trained MLM head
  ✓ PCL replaces SupCon (works at batch_size=1)
  ✓ R-Drop: two forward passes with KL consistency
  ✓ T-CLN for Subtask B cross-topic invariance
  ✓ Back-translation augmentation replaces entity-swap
  ✗ Removed: CDCM, SupCon, NLI head, TA attention, entity-swap

Unified for Subtask A and B via --task flag.
"""

import os
import sys
import re
import random
import argparse
import logging
import importlib
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import Counter


def _is_kaggle() -> bool:
    return os.path.exists("/kaggle")


def _ensure_runtime_dependencies() -> None:
    """Kaggle-safe dependency bootstrap."""
    required = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("sklearn", "scikit-learn"),
        ("sentencepiece", "sentencepiece"),
        ("protobuf", "protobuf"),
    ]
    missing = []
    for module_name, pip_name in required:
        try:
            importlib.import_module(module_name)
        except Exception:
            missing.append(pip_name)
    if not missing:
        return
    if not _is_kaggle():
        raise RuntimeError(f"Missing: {missing}")
    print(f"[TIDEv23] Installing: {missing}")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *missing]
    )
    for module_name, _ in required:
        importlib.import_module(module_name)


_ensure_runtime_dependencies()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    TIDEv23Config,
    SUBTASK_A_LABEL2ID, SUBTASK_A_ID2LABEL,
    SUBTASK_B_LABEL2ID, SUBTASK_B_ID2LABEL,
    TARGET_A, KAGGLE_PATHS,
    SUBTASK_B_TOPICS, SUBTASK_B_TOPIC2ID,
)
from model import PASTIDEv23
from modules.losses import FocalLoss, RDropLoss

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Arabic preprocessing (Subtask B)
# ═══════════════════════════════════════════════════════════════════════

def normalize_arabic(text: str) -> str:
    """
    Normalize Arabic text for mDeBERTa:
      1. Unify Alef forms (أ إ آ → ا)
      2. Unify Ya (ى → ي)
      3. Remove Tashkeel (diacritics)
      4. Remove Tatweel (Kashida ـ)
    """
    # Alef normalization
    text = re.sub(r'[أإآ]', 'ا', text)
    # Ya normalization
    text = text.replace('ى', 'ي')
    # Ta-Marbuta normalization (optional — keep as-is for mDeBERTa)
    # text = text.replace('ة', 'ه')
    # Remove diacritics (Tashkeel)
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
    # Remove Tatweel
    text = text.replace('\u0640', '')
    return text.strip()


# ═══════════════════════════════════════════════════════════════════════
# Dataset — Statement Tuning format with [MASK]
# ═══════════════════════════════════════════════════════════════════════

class PASTIDEv23Dataset(Dataset):
    """
    Statement Tuning encoding:
        [CLS] text [SEP] Regarding {target}, this author's stance is [MASK]. [SEP]

    The [MASK] position is tracked for extracting MLM logits.
    For Subtask B, topic_ids are provided for T-CLN.
    """

    def __init__(
        self,
        texts: List[str],
        targets: List[str],
        labels: List[int],
        tokenizer,
        task: str = "A",
        max_length: int = 256,
        topic_ids: Optional[List[int]] = None,
    ):
        self.texts = texts
        self.targets = targets
        self.labels = labels
        self.tokenizer = tokenizer
        self.task = task.upper()
        self.max_length = max_length
        self.topic_ids = topic_ids
        self.mask_token = tokenizer.mask_token
        self.mask_token_id = tokenizer.mask_token_id

        # Pre-build statement templates
        self.templates = self._build_templates()

    def _build_templates(self) -> List[str]:
        """Build the cloze template for each sample."""
        templates = []
        for i, target in enumerate(self.targets):
            if self.task == "A":
                tmpl = (
                    f"Regarding {target}, "
                    f"this author's stance is {self.mask_token}."
                )
            else:
                tmpl = (
                    f"Regarding {target}, "
                    f"this author's stance is {self.mask_token}."
                )
            templates.append(tmpl)
        return templates

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        template = self.templates[idx]

        # Encode: [CLS] text [SEP] template_with_[MASK] [SEP]
        enc = self.tokenizer(
            text,
            template,
            max_length=self.max_length,
            padding="max_length",
            truncation="only_first",   # never truncate the template
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].squeeze(0)        # [L]
        attention_mask = enc["attention_mask"].squeeze(0)  # [L]

        # Find [MASK] position
        mask_positions = (input_ids == self.mask_token_id).nonzero(
            as_tuple=True
        )[0]

        if len(mask_positions) > 0:
            mask_pos = mask_positions[0].item()  # first [MASK]
        else:
            # Fallback: shouldn't happen if template fits in max_length
            mask_pos = 0
            logger.warning(
                f"[MASK] not found in sample {idx}, "
                f"text_len={len(text)}, using pos 0"
            )

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mask_positions": torch.tensor(mask_pos, dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }

        # Topic IDs for T-CLN (Subtask B)
        if self.topic_ids is not None:
            item["topic_ids"] = torch.tensor(
                self.topic_ids[idx], dtype=torch.long,
            )

        return item


# ═══════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════

def _norm_label(label: Any, task: str) -> int:
    key = str(label).strip()
    if task == "B":
        key = key.lower()
    mapping = SUBTASK_A_LABEL2ID if task == "A" else SUBTASK_B_LABEL2ID
    return mapping[key]


def load_data(
    data_dir: str,
    task: str,
) -> Tuple[List[str], List[str], List[int], Optional[List[int]]]:
    """
    Returns (texts, targets, labels, topic_ids).
    topic_ids is None for Subtask A.
    """
    task = task.upper()
    csv_key = "A_train" if task == "A" else "B_train"
    csv_path = Path(data_dir) / KAGGLE_PATHS[csv_key]
    df = pd.read_csv(csv_path, encoding="utf-8")
    logger.info(f"Loaded {len(df)} rows from {csv_path}")

    topic_ids = None

    if task == "A":
        texts = df["text"].astype(str).tolist()
        targets = [TARGET_A] * len(texts)
        labels = [_norm_label(l, "A") for l in df["label"]]
    else:
        # Arabic preprocessing
        texts = [
            normalize_arabic(str(t)) for t in df["sentence"].tolist()
        ]
        targets = df["topic"].astype(str).tolist()
        labels = [_norm_label(l, "B") for l in df["label"]]
        topic_ids = [SUBTASK_B_TOPIC2ID.get(t, 0) for t in targets]

    return texts, targets, labels, topic_ids


# ── Back-Translation Augmentation ────────────────────────────────────

def _try_load_translation_model(
    src_lang: str,
    tgt_lang: str,
) -> Optional[Any]:
    """Try to load an opus-mt translation model. Returns None if unavailable."""
    try:
        from transformers import MarianMTModel, MarianTokenizer
        model_name = f"Helsinki-NLP/opus-mt-{src_lang}-{tgt_lang}"
        tok = MarianTokenizer.from_pretrained(model_name)
        mdl = MarianMTModel.from_pretrained(model_name)
        return tok, mdl
    except Exception:
        return None


def back_translate_batch(
    texts: List[str],
    fwd_tok, fwd_mdl,
    bwd_tok, bwd_mdl,
    device: torch.device,
    batch_size: int = 16,
) -> List[str]:
    """Translate texts: src → pivot → src (back-translation)."""
    augmented = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        # Forward: src → pivot
        fwd_enc = fwd_tok(
            batch, return_tensors="pt", padding=True, truncation=True,
            max_length=256,
        ).to(device)
        with torch.no_grad():
            fwd_out = fwd_mdl.generate(**fwd_enc, max_length=256)
        pivot = fwd_tok.batch_decode(fwd_out, skip_special_tokens=True)

        # Backward: pivot → src
        bwd_enc = bwd_tok(
            pivot, return_tensors="pt", padding=True, truncation=True,
            max_length=256,
        ).to(device)
        with torch.no_grad():
            bwd_out = bwd_mdl.generate(**bwd_enc, max_length=256)
        result = bwd_tok.batch_decode(bwd_out, skip_special_tokens=True)

        augmented.extend(result)

    return augmented


def augment_with_back_translation(
    texts: List[str],
    targets: List[str],
    labels: List[int],
    topic_ids: Optional[List[int]],
    task: str,
    ratio: float = 1.0,
    device: torch.device = None,
) -> Tuple[List[str], List[str], List[int], Optional[List[int]]]:
    """
    Augment training data via back-translation.
    Falls back to no augmentation if translation models unavailable.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_aug = int(len(texts) * ratio)
    indices = random.sample(range(len(texts)), min(n_aug, len(texts)))
    src_texts = [texts[i] for i in indices]

    if task.upper() == "A":
        src_lang, pivot_lang = "en", "de"
    else:
        src_lang, pivot_lang = "ar", "en"

    # Try loading translation models
    fwd = _try_load_translation_model(src_lang, pivot_lang)
    bwd = _try_load_translation_model(pivot_lang, src_lang)

    if fwd is None or bwd is None:
        logger.warning(
            f"Back-translation models unavailable "
            f"({src_lang}↔{pivot_lang}). Skipping augmentation."
        )
        return texts, targets, labels, topic_ids

    fwd_tok, fwd_mdl = fwd
    bwd_tok, bwd_mdl = bwd
    fwd_mdl.to(device).eval()
    bwd_mdl.to(device).eval()

    logger.info(
        f"Back-translating {len(src_texts)} samples "
        f"({src_lang}→{pivot_lang}→{src_lang})..."
    )
    aug_texts = back_translate_batch(
        src_texts, fwd_tok, fwd_mdl, bwd_tok, bwd_mdl, device,
    )

    # Clean up translation models to free GPU memory
    del fwd_mdl, bwd_mdl, fwd_tok, bwd_tok
    torch.cuda.empty_cache()

    aug_targets = [targets[i] for i in indices]
    aug_labels = [labels[i] for i in indices]
    aug_topic_ids = None
    if topic_ids is not None:
        aug_topic_ids = [topic_ids[i] for i in indices]

    all_texts = texts + aug_texts
    all_targets = targets + aug_targets
    all_labels = labels + aug_labels
    all_topics = None
    if topic_ids is not None and aug_topic_ids is not None:
        all_topics = topic_ids + aug_topic_ids

    logger.info(f"Augmented: {len(texts)} → {len(all_texts)} samples")
    return all_texts, all_targets, all_labels, all_topics


# ═══════════════════════════════════════════════════════════════════════
# K-Fold Trainer
# ═══════════════════════════════════════════════════════════════════════

class KFoldTrainer:

    def __init__(
        self,
        config: TIDEv23Config,
        task: str,
        output_dir: str,
        tokenizer,
    ):
        self.config = config
        self.task = task.upper()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer = tokenizer
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.num_gpus = (
            torch.cuda.device_count() if torch.cuda.is_available() else 0
        )

    # ── helpers ──────────────────────────────────────────────────────

    def _compute_class_weights(self, labels: List[int]) -> torch.Tensor:
        counts = Counter(labels)
        total = sum(counts.values())
        n_cls = self.config.num_classes
        weights = torch.zeros(n_cls)
        for c in range(n_cls):
            weights[c] = total / (n_cls * max(counts.get(c, 1), 1))
        return weights

    def _build_loss_functions(
        self,
        class_weights: torch.Tensor,
    ) -> Tuple[nn.Module, Optional[nn.Module]]:
        """Return (statement_loss, rdrop_loss)."""
        c = self.config

        # Primary: focal loss for statement tuning logits
        if c.use_focal_loss:
            stmt_loss = FocalLoss(
                gamma=c.focal_gamma,
                weight=class_weights if c.use_class_weights else None,
                label_smoothing=c.label_smoothing,
            )
        else:
            stmt_loss = nn.CrossEntropyLoss(
                weight=class_weights if c.use_class_weights else None,
                label_smoothing=c.label_smoothing,
            )

        # R-Drop
        rdrop_loss = RDropLoss() if c.use_rdrop else None

        return stmt_loss, rdrop_loss

    # ── single fold ──────────────────────────────────────────────────

    def train_one_fold(
        self,
        fold: int,
        tr_texts: List[str],
        tr_targets: List[str],
        tr_labels: List[int],
        tr_topic_ids: Optional[List[int]],
        va_texts: List[str],
        va_targets: List[str],
        va_labels: List[int],
        va_topic_ids: Optional[List[int]],
    ) -> Tuple[float, str]:
        """Train a single fold. Returns (best_macro_f1, checkpoint_path)."""
        c = self.config
        logger.info(f"{'═' * 60}")
        logger.info(f"  Fold {fold + 1}/{c.num_folds}")
        logger.info(f"{'═' * 60}")

        # Datasets
        train_ds = PASTIDEv23Dataset(
            tr_texts, tr_targets, tr_labels, self.tokenizer,
            task=self.task, max_length=c.max_seq_length,
            topic_ids=tr_topic_ids,
        )
        val_ds = PASTIDEv23Dataset(
            va_texts, va_targets, va_labels, self.tokenizer,
            task=self.task, max_length=c.max_seq_length,
            topic_ids=va_topic_ids,
        )

        bs = c.per_gpu_batch_size * max(1, self.num_gpus)
        train_loader = DataLoader(
            train_ds, batch_size=bs, shuffle=True,
            num_workers=2, pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=bs * 2, shuffle=False,
            num_workers=2, pin_memory=True,
        )

        # Model
        model = PASTIDEv23(c)
        model.to(self.device)

        # Set verbalizer (convert words → token IDs)
        model.set_verbalizer(self.tokenizer, c.verbalizer)

        raw = model
        if self.num_gpus > 1:
            model = nn.DataParallel(model)
            raw = model.module

        # Loss functions
        cw = self._compute_class_weights(tr_labels)
        stmt_loss_fn, rdrop_loss_fn = self._build_loss_functions(cw)
        stmt_loss_fn = stmt_loss_fn.to(self.device)

        # Stage 1: freeze backbone, train only new heads
        raw.freeze_backbone()
        param_groups = raw.get_param_groups(c.learning_rate, c.head_lr_multiplier)
        optimizer = AdamW(param_groups, weight_decay=c.weight_decay)

        total_steps = (
            (len(train_loader) // c.gradient_accumulation_steps) * c.num_epochs
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * c.warmup_ratio),
            num_training_steps=total_steps,
        )
        scaler = torch.cuda.amp.GradScaler(enabled=c.mixed_precision)

        best_f1 = 0.0
        patience_ctr = 0
        ckpt_path = str(self.output_dir / f"fold_{fold}_best.pt")

        for epoch in range(c.num_epochs):
            # ── Stage transition ─────────────────────────────────────
            if epoch == c.freeze_backbone_epochs:
                logger.info(
                    f"[Stage 2] Unfreezing backbone with LLRD "
                    f"(decay={c.llrd_decay})"
                )
                raw.unfreeze_backbone()
                param_groups = raw.get_param_groups(
                    c.learning_rate, c.head_lr_multiplier,
                )
                optimizer = AdamW(
                    param_groups, weight_decay=c.weight_decay,
                )
                remaining = total_steps - (
                    epoch * len(train_loader)
                    // c.gradient_accumulation_steps
                )
                scheduler = get_linear_schedule_with_warmup(
                    optimizer,
                    num_warmup_steps=int(remaining * 0.05),
                    num_training_steps=remaining,
                )

            stage = 1 if epoch < c.freeze_backbone_epochs else 2

            # ── Train epoch ──────────────────────────────────────────
            model.train()
            total_loss = 0.0
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                with torch.cuda.amp.autocast(enabled=c.mixed_precision):
                    # Forward pass 1
                    outputs1 = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        mask_positions=batch["mask_positions"],
                        topic_ids=batch.get("topic_ids"),
                    )

                    # Primary statement tuning loss
                    loss_stmt1 = stmt_loss_fn(
                        outputs1["logits"], batch["labels"],
                    )

                    # PCL loss on pass 1
                    loss_pcl1 = torch.tensor(0.0, device=self.device)
                    if c.use_pcl:
                        if self.num_gpus > 1:
                            loss_pcl1 = raw.compute_pcl_loss(
                                outputs1["mask_hidden"], batch["labels"],
                            )
                        else:
                            loss_pcl1 = model.compute_pcl_loss(
                                outputs1["mask_hidden"], batch["labels"],
                            )

                    # R-Drop: forward pass 2 (different dropout mask)
                    loss_rdrop = torch.tensor(0.0, device=self.device)
                    loss_stmt2 = torch.tensor(0.0, device=self.device)
                    loss_pcl2 = torch.tensor(0.0, device=self.device)

                    if c.use_rdrop and rdrop_loss_fn is not None:
                        outputs2 = model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            mask_positions=batch["mask_positions"],
                            topic_ids=batch.get("topic_ids"),
                        )

                        loss_stmt2 = stmt_loss_fn(
                            outputs2["logits"], batch["labels"],
                        )

                        loss_rdrop = c.rdrop_weight * rdrop_loss_fn(
                            outputs1["logits"], outputs2["logits"],
                        )

                        if c.use_pcl:
                            if self.num_gpus > 1:
                                loss_pcl2 = raw.compute_pcl_loss(
                                    outputs2["mask_hidden"],
                                    batch["labels"],
                                )
                            else:
                                loss_pcl2 = model.compute_pcl_loss(
                                    outputs2["mask_hidden"],
                                    batch["labels"],
                                )

                    # ── Aggregate loss ───────────────────────────────
                    if c.use_rdrop:
                        # Average statement loss over both passes
                        loss_stmt = 0.5 * (loss_stmt1 + loss_stmt2)
                        loss_pcl = 0.5 * c.pcl_weight * (
                            loss_pcl1 + loss_pcl2
                        )
                    else:
                        loss_stmt = loss_stmt1
                        loss_pcl = c.pcl_weight * loss_pcl1

                    loss = loss_stmt + loss_pcl + loss_rdrop

                    if loss.dim() > 0:
                        loss = loss.mean()
                    loss = loss / c.gradient_accumulation_steps

                scaler.scale(loss).backward()

                if (step + 1) % c.gradient_accumulation_steps == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), c.max_grad_norm,
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()

                total_loss += loss.item() * c.gradient_accumulation_steps

            avg_loss = total_loss / max(len(train_loader), 1)

            # ── Validate ─────────────────────────────────────────────
            val_f1, val_acc, val_loss = self._evaluate(
                model, val_loader, stmt_loss_fn,
            )

            # PCL prototype logging
            pcl_str = ""
            if raw.pcl_head is not None:
                norms = raw.pcl_head.get_prototype_norms()
                pcl_str = (
                    f"  Proto_‖·‖=["
                    f"{', '.join(f'{n:.2f}' for n in norms.tolist())}]"
                )

            logger.info(
                f"Fold {fold+1} Ep {epoch} (S{stage}): "
                f"tr={avg_loss:.4f}  val={val_loss:.4f}  "
                f"acc={val_acc:.4f}  F1={val_f1:.4f}{pcl_str}"
            )

            if val_f1 > best_f1:
                best_f1 = val_f1
                patience_ctr = 0
                self._save(raw, ckpt_path, epoch, val_f1)
            else:
                patience_ctr += 1
                if patience_ctr >= c.patience:
                    logger.info(f"Early stop at epoch {epoch}")
                    break

        logger.info(f"Fold {fold+1} best F1: {best_f1:.4f}")
        del model, optimizer, scaler
        torch.cuda.empty_cache()
        return best_f1, ckpt_path

    # ── evaluation ───────────────────────────────────────────────────

    @torch.no_grad()
    def _evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        loss_fn: nn.Module,
    ) -> Tuple[float, float, float]:
        model.eval()
        preds_all: List[int] = []
        labels_all: List[int] = []
        total_loss = 0.0

        for batch in loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.cuda.amp.autocast(enabled=self.config.mixed_precision):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    mask_positions=batch["mask_positions"],
                    topic_ids=batch.get("topic_ids"),
                )
            logits = outputs["logits"]
            total_loss += loss_fn(logits, batch["labels"]).item()
            preds_all.extend(outputs["predicted"].cpu().tolist())
            labels_all.extend(batch["labels"].cpu().tolist())

        f1 = f1_score(labels_all, preds_all, average="macro")
        acc = sum(
            p == l for p, l in zip(preds_all, labels_all)
        ) / max(len(labels_all), 1)
        return f1, acc, total_loss / max(len(loader), 1)

    def _save(
        self,
        model: PASTIDEv23,
        path: str,
        epoch: int,
        f1: float,
    ):
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_macro_f1": f1,
                "config": {
                    "model_name": model.config.model_name,
                    "use_t_cln": model.config.use_t_cln,
                    "use_pcl": model.config.use_pcl,
                    "use_rdrop": model.config.use_rdrop,
                },
            },
            path,
        )
        logger.info(f"  Saved (F1={f1:.4f}) → {path}")

    # ── k-fold orchestration ─────────────────────────────────────────

    def run_kfold(
        self,
        texts: List[str],
        targets: List[str],
        labels: List[int],
        topic_ids: Optional[List[int]] = None,
    ) -> List[str]:
        c = self.config
        skf = StratifiedKFold(
            n_splits=c.num_folds, shuffle=True, random_state=42,
        )
        ckpts: List[str] = []
        all_f1s: List[float] = []

        for fold, (tr_idx, va_idx) in enumerate(skf.split(texts, labels)):
            tr_t = [texts[i] for i in tr_idx]
            tr_tg = [targets[i] for i in tr_idx]
            tr_l = [labels[i] for i in tr_idx]
            va_t = [texts[i] for i in va_idx]
            va_tg = [targets[i] for i in va_idx]
            va_l = [labels[i] for i in va_idx]

            tr_topic = None
            va_topic = None
            if topic_ids is not None:
                tr_topic = [topic_ids[i] for i in tr_idx]
                va_topic = [topic_ids[i] for i in va_idx]

            # Back-translation augmentation on training split
            if c.use_back_translation and c.augment_ratio > 0:
                tr_t, tr_tg, tr_l, tr_topic = (
                    augment_with_back_translation(
                        tr_t, tr_tg, tr_l, tr_topic,
                        self.task, c.augment_ratio, self.device,
                    )
                )

            f1, ckpt = self.train_one_fold(
                fold,
                tr_t, tr_tg, tr_l, tr_topic,
                va_t, va_tg, va_l, va_topic,
            )
            ckpts.append(ckpt)
            all_f1s.append(f1)

        avg = sum(all_f1s) / len(all_f1s)
        logger.info(f"CV average F1: {avg:.4f}  (per-fold: {all_f1s})")
        return ckpts


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="TIDE v23 (PAST-TIDE) Training")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/kaggle/working/checkpoints_v23",
    )
    parser.add_argument(
        "--task", type=str, default="A", choices=["A", "B", "a", "b"],
    )
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument(
        "--no_backtrans", action="store_true",
        help="Disable back-translation augmentation",
    )
    args = parser.parse_args()

    task = args.task.upper()
    config = TIDEv23Config()
    config.num_epochs = args.num_epochs
    config.num_folds = args.num_folds

    if args.no_backtrans:
        config.use_back_translation = False

    # Enable T-CLN for Subtask B
    if task == "B":
        config.use_t_cln = True

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    texts, targets, labels, topic_ids = load_data(args.data_dir, task)

    logger.info(f"Task: {task}")
    logger.info(f"Samples: {len(texts)}")
    logger.info(f"Label distribution: {Counter(labels)}")
    logger.info(f"Config: PCL={config.use_pcl}, T-CLN={config.use_t_cln}, "
                f"R-Drop={config.use_rdrop}")

    trainer = KFoldTrainer(config, task, args.output_dir, tokenizer)
    ckpts = trainer.run_kfold(texts, targets, labels, topic_ids)

    logger.info(f"All checkpoints: {ckpts}")
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
