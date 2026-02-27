"""
TIDE v23 Inference Script – PAST-TIDE
======================================
Ensemble inference across K-fold checkpoints using verbalizer-based
classification from the pre-trained MLM head.

No R-Drop at inference time — single forward pass per model.
Final predictions are majority vote across folds.
"""

import os
import sys
import re
import argparse
import logging
import importlib
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter

def _is_kaggle() -> bool:
    return os.path.exists("/kaggle")


def _ensure_runtime_dependencies() -> None:
    required = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("torch", "torch"),
        ("transformers", "transformers"),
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


_ensure_runtime_dependencies()

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    TIDEv23Config,
    SUBTASK_A_ID2LABEL, SUBTASK_B_ID2LABEL,
    TARGET_A, KAGGLE_PATHS,
    SUBTASK_B_TOPIC2ID,
)
from model import PASTIDEv23

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Arabic preprocessing (same as train)
# ═══════════════════════════════════════════════════════════════════════

def normalize_arabic(text: str) -> str:
    text = re.sub(r'[أإآ]', 'ا', text)
    text = text.replace('ى', 'ي')
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
    text = text.replace('\u0640', '')
    return text.strip()


# ═══════════════════════════════════════════════════════════════════════
# Inference Dataset (no labels)
# ═══════════════════════════════════════════════════════════════════════

class PASTIDEv23InferenceDataset(Dataset):
    """Same encoding as training but without labels."""

    def __init__(
        self,
        texts: List[str],
        targets: List[str],
        tokenizer,
        task: str = "A",
        max_length: int = 256,
        topic_ids: Optional[List[int]] = None,
    ):
        self.texts = texts
        self.targets = targets
        self.tokenizer = tokenizer
        self.task = task.upper()
        self.max_length = max_length
        self.topic_ids = topic_ids
        self.mask_token = tokenizer.mask_token
        self.mask_token_id = tokenizer.mask_token_id
        self.templates = self._build_templates()

    def _build_templates(self) -> List[str]:
        templates = []
        for target in self.targets:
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

        enc = self.tokenizer(
            text,
            template,
            max_length=self.max_length,
            padding="max_length",
            truncation="only_first",
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        mask_positions = (input_ids == self.mask_token_id).nonzero(
            as_tuple=True
        )[0]
        mask_pos = mask_positions[0].item() if len(mask_positions) > 0 else 0

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mask_positions": torch.tensor(mask_pos, dtype=torch.long),
        }

        if self.topic_ids is not None:
            item["topic_ids"] = torch.tensor(
                self.topic_ids[idx], dtype=torch.long,
            )

        return item


# ═══════════════════════════════════════════════════════════════════════
# Inference logic
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_with_model(
    model: PASTIDEv23,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[List[int], np.ndarray]:
    """Single-model inference. Returns (predictions, probabilities)."""
    model.eval()
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                mask_positions=batch["mask_positions"],
                topic_ids=batch.get("topic_ids"),
            )

        all_preds.extend(outputs["predicted"].cpu().tolist())
        all_probs.append(outputs["probs"].cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    return all_preds, probs


def ensemble_predict(
    config: TIDEv23Config,
    checkpoint_paths: List[str],
    loader: DataLoader,
    tokenizer,
    device: torch.device,
    strategy: str = "prob_avg",
) -> Tuple[List[int], np.ndarray]:
    """
    Ensemble across K-fold checkpoints.
    
    Strategies:
      - "prob_avg": Average class probabilities, then argmax.
      - "majority_vote": Each model votes, majority wins.
    """
    n_models = len(checkpoint_paths)
    all_probs = []
    all_votes = []

    for i, ckpt_path in enumerate(checkpoint_paths):
        logger.info(f"Loading fold {i}: {ckpt_path}")

        model = PASTIDEv23(config)
        # Set verbalizer BEFORE loading state dict so buffer shapes match
        model.set_verbalizer(tokenizer, config.verbalizer)
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)

        preds, probs = predict_with_model(
            model, loader, device, use_amp=config.mixed_precision,
        )
        all_probs.append(probs)
        all_votes.append(preds)

        del model
        torch.cuda.empty_cache()

    if strategy == "prob_avg":
        # Average probabilities across models
        avg_probs = np.mean(all_probs, axis=0)
        final_preds = avg_probs.argmax(axis=1).tolist()
        return final_preds, avg_probs
    else:
        # Majority vote
        votes = np.array(all_votes)  # [n_models, n_samples]
        final = []
        for j in range(votes.shape[1]):
            counts = Counter(votes[:, j].tolist())
            final.append(counts.most_common(1)[0][0])
        avg_probs = np.mean(all_probs, axis=0)
        return final, avg_probs


# ═══════════════════════════════════════════════════════════════════════
# Data loading (test set)
# ═══════════════════════════════════════════════════════════════════════

def load_test_data(
    data_dir: str,
    task: str,
) -> Tuple[pd.DataFrame, List[str], List[str], Optional[List[int]]]:
    """Load test data (no labels). Returns (df, texts, targets, topic_ids)."""
    task = task.upper()
    csv_key = "A_test" if task == "A" else "B_test"
    csv_path = Path(data_dir) / KAGGLE_PATHS[csv_key]
    df = pd.read_csv(csv_path, encoding="utf-8")
    logger.info(f"Test data: {len(df)} rows from {csv_path}")

    topic_ids = None

    if task == "A":
        texts = df["text"].astype(str).tolist()
        targets = [TARGET_A] * len(texts)
    else:
        texts = [normalize_arabic(str(t)) for t in df["sentence"].tolist()]
        targets = df["topic"].astype(str).tolist()
        topic_ids = [SUBTASK_B_TOPIC2ID.get(t, 0) for t in targets]

    return df, texts, targets, topic_ids


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="TIDE v23 (PAST-TIDE) Inference",
    )
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="/kaggle/working/checkpoints_v23",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="/kaggle/working/submission_v23.csv",
    )
    parser.add_argument(
        "--task", type=str, default="A", choices=["A", "B", "a", "b"],
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="prob_avg",
        choices=["prob_avg", "majority_vote"],
    )
    args = parser.parse_args()

    task = args.task.upper()
    config = TIDEv23Config()
    if task == "B":
        config.use_t_cln = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    # Load test data
    df, texts, targets, topic_ids = load_test_data(args.data_dir, task)

    # Build dataset & loader
    test_ds = PASTIDEv23InferenceDataset(
        texts, targets, tokenizer,
        task=task, max_length=config.max_seq_length,
        topic_ids=topic_ids,
    )
    test_loader = DataLoader(
        test_ds, batch_size=config.per_gpu_batch_size * 2,
        shuffle=False, num_workers=2, pin_memory=True,
    )

    # Discover checkpoints
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_paths = sorted(ckpt_dir.glob("fold_*_best.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(
            f"No checkpoints found at {ckpt_dir}/fold_*_best.pt"
        )
    ckpt_paths = [str(p) for p in ckpt_paths]
    logger.info(f"Found {len(ckpt_paths)} fold checkpoints")

    # Ensemble inference
    preds, probs = ensemble_predict(
        config, ckpt_paths, test_loader, tokenizer, device,
        strategy=args.strategy,
    )

    # Map predictions back to label strings
    id2label = SUBTASK_A_ID2LABEL if task == "A" else SUBTASK_B_ID2LABEL
    pred_labels = [id2label[p] for p in preds]

    # Build submission CSV
    df["label"] = pred_labels
    if task == "A":
        out_cols = ["text", "label"]
    else:
        out_cols = ["sentence", "topic", "label"]

    # Keep only required columns
    out_cols = [c for c in out_cols if c in df.columns]
    df[out_cols].to_csv(args.output_path, index=False, encoding="utf-8")

    # Summary
    logger.info(f"Predictions saved to {args.output_path}")
    logger.info(f"Distribution: {Counter(pred_labels)}")

    # Confidence statistics
    max_probs = probs.max(axis=1)
    logger.info(
        f"Confidence: mean={max_probs.mean():.3f}  "
        f"min={max_probs.min():.3f}  max={max_probs.max():.3f}"
    )


if __name__ == "__main__":
    main()
