"""
TIDE v23 – Prototype-Anchored Statement Tuning (PAST-TIDE)
===========================================================
Architecture
    mDeBERTa-v3-base  (loaded via AutoModelForMaskedLM for pre-trained LM head)
      └─ Statement Tuning interface  (cloze [MASK] + verbalizer)
      └─ Topic-Conditional LayerNorm (Subtask B — dynamic γ/β from topic)
      └─ Prototypical Contrastive head (3 learnable class prototypes)
      └─ R-Drop  (two forward passes, handled in training loop)

The "implication paradigm":
  Instead of  f(CLS) → stance_label,
  we compute  P([MASK] = verbalizer_word | text, template) → stance_label.
  This reuses the pre-trained MLM head as a "warm-start" classifier,
  giving far better sample efficiency on 1,400 samples.
"""

import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Any, List
from transformers import AutoModelForMaskedLM, AutoConfig, AutoTokenizer

try:
    from .config import TIDEv23Config
    from .modules.pcl import PrototypicalContrastiveHead
    from .modules.t_cln import TopicConditionalLayerNorm
except ImportError:
    from config import TIDEv23Config
    from modules.pcl import PrototypicalContrastiveHead
    from modules.t_cln import TopicConditionalLayerNorm


class PASTIDEv23(nn.Module):
    """
    Prototype-Anchored Statement Tuning with Topic-Invariant Normalization.

    Forward pass:
        1. Encode [CLS] text [SEP] template_with_[MASK] [SEP]
        2. (Optional) Apply T-CLN to hidden states using topic_ids
        3. Extract hidden state at [MASK] position
        4. Pass through pre-trained MLM head → vocab logits
        5. Aggregate verbalizer token log-probs → class logits
        6. (Training) PCL loss computed on [MASK] embedding
        7. (Training) R-Drop computed externally on two forward passes
    """

    def __init__(self, config: Optional[TIDEv23Config] = None):
        super().__init__()
        self.config = config or TIDEv23Config()
        c = self.config

        # ── 1. Load backbone + pre-trained MLM head ─────────────────
        mlm_model = AutoModelForMaskedLM.from_pretrained(c.model_name)
        self.encoder = mlm_model.deberta     # DebertaV2Model
        self.lm_head = mlm_model.cls         # DebertaV2OnlyMLMHead

        enc_cfg = AutoConfig.from_pretrained(c.model_name)
        self.encoder_dim = enc_cfg.hidden_size  # 768

        # Ensure embedding weights stay tied (MLM decoder ↔ embeddings)
        if hasattr(self.lm_head, 'predictions') and \
           hasattr(self.lm_head.predictions, 'decoder'):
            self.lm_head.predictions.decoder.weight = (
                self.encoder.embeddings.word_embeddings.weight
            )

        if c.gradient_checkpointing:
            try:
                self.encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.encoder.gradient_checkpointing_enable()

        # ── 2. Topic-Conditional Layer Normalization (Subtask B) ────
        self.t_cln = None
        if c.use_t_cln:
            self.t_cln = TopicConditionalLayerNorm(
                hidden_dim=self.encoder_dim,
                topic_dim=c.t_cln_topic_dim,
                num_topics=c.num_topics,
            )

        # ── 3. Prototypical Contrastive Head ────────────────────────
        self.pcl_head = None
        if c.use_pcl:
            self.pcl_head = PrototypicalContrastiveHead(
                num_classes=c.num_classes,
                hidden_dim=self.encoder_dim,
                temperature=c.pcl_temperature,
            )

        # ── 4. Verbalizer buffers (initialized via set_verbalizer) ──
        # These are registered as buffers so they move with .to(device)
        # verbalizer_ids:  [num_classes, max_verbalizer_len]
        # verbalizer_mask: [num_classes, max_verbalizer_len]
        self.register_buffer(
            "verbalizer_ids",
            torch.zeros(c.num_classes, 1, dtype=torch.long),
        )
        self.register_buffer(
            "verbalizer_mask",
            torch.zeros(c.num_classes, 1, dtype=torch.float),
        )

    # ----------------------------------------------------------------
    #  Verbalizer setup
    # ----------------------------------------------------------------
    def set_verbalizer(
        self,
        tokenizer,
        verbalizer_map: Dict[int, List[str]],
    ) -> None:
        """
        Convert verbalizer words to token IDs and register as buffers.

        For multi-subword words, we take the FIRST subword token,
        which carries the primary semantic content in SentencePiece.

        Parameters
        ----------
        tokenizer : PreTrainedTokenizer
        verbalizer_map : dict  {class_idx: [word1, word2, ...]}
        """
        max_len = max(len(words) for words in verbalizer_map.values())
        num_classes = len(verbalizer_map)

        ids = torch.zeros(num_classes, max_len, dtype=torch.long)
        mask = torch.zeros(num_classes, max_len, dtype=torch.float)

        for cls_idx in sorted(verbalizer_map.keys()):
            words = verbalizer_map[cls_idx]
            for j, word in enumerate(words):
                token_ids = tokenizer.encode(word, add_special_tokens=False)
                if len(token_ids) > 0:
                    ids[cls_idx, j] = token_ids[0]  # first subword
                    mask[cls_idx, j] = 1.0

        # Re-register buffers with correct shapes
        device = self.verbalizer_ids.device
        self.verbalizer_ids = ids.to(device)
        self.verbalizer_mask = mask.to(device)

    # ----------------------------------------------------------------
    #  Forward
    # ----------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mask_positions: torch.Tensor,
        topic_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Parameters
        ----------
        input_ids      : [B, L]
        attention_mask  : [B, L]
        mask_positions  : [B]   position of [MASK] token per sample
        topic_ids       : [B]   topic index for T-CLN (Subtask B only)
        labels          : [B]   (unused here; loss computed externally)

        Returns
        -------
        dict with: logits, probs, predicted, mask_hidden
        """
        batch_size = input_ids.size(0)

        # ── Encode ──────────────────────────────────────────────────
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state  # [B, L, H]

        # ── T-CLN (Subtask B: topic-conditional normalization) ──────
        if self.t_cln is not None and topic_ids is not None:
            hidden_states = self.t_cln(hidden_states, topic_ids)

        # ── Extract [MASK] hidden states ────────────────────────────
        # mask_positions: [B] — index of [MASK] token in each sequence
        mask_hidden = hidden_states[
            torch.arange(batch_size, device=hidden_states.device),
            mask_positions,
        ]  # [B, H]

        # ── MLM head → vocabulary logits at [MASK] position ────────
        # Expand to [B, 1, H] for the LM head, then squeeze back
        mlm_logits = self.lm_head(
            mask_hidden.unsqueeze(1)
        ).squeeze(1)  # [B, vocab_size]

        # ── Verbalizer mapping: vocab logits → class logits ────────
        # Aggregate log-probabilities for each class's verbalizer tokens
        mlm_log_probs = F.log_softmax(mlm_logits, dim=-1)  # [B, V]

        num_classes = self.verbalizer_ids.size(0)
        max_verb_len = self.verbalizer_ids.size(1)

        # Gather log-probs at verbalizer positions
        # verb_ids: [C, W] → expand to [B, C, W]
        verb_ids = self.verbalizer_ids.unsqueeze(0).expand(
            batch_size, -1, -1
        )  # [B, C, W]
        verb_mask = self.verbalizer_mask.unsqueeze(0).expand(
            batch_size, -1, -1
        )  # [B, C, W]

        # Expand mlm_log_probs for gathering: [B, V] → [B, C, V]
        expanded_lp = mlm_log_probs.unsqueeze(1).expand(
            -1, num_classes, -1
        )  # [B, C, V]

        verb_log_probs = torch.gather(
            expanded_lp, dim=2, index=verb_ids,
        )  # [B, C, W]

        # Masked average of verbalizer log-probs → class score
        verb_log_probs = verb_log_probs * verb_mask
        class_logits = verb_log_probs.sum(dim=2) / verb_mask.sum(
            dim=2
        ).clamp(min=1.0)  # [B, C]

        probs = F.softmax(class_logits, dim=-1)
        predicted = probs.argmax(dim=-1)

        result: Dict[str, Any] = {
            "logits": class_logits,
            "probs": probs,
            "predicted": predicted,
            "mask_hidden": mask_hidden,   # for PCL loss
        }

        return result

    # ----------------------------------------------------------------
    #  PCL loss helper (called from training loop)
    # ----------------------------------------------------------------
    def compute_pcl_loss(
        self,
        mask_hidden: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute prototypical contrastive loss if PCL head exists."""
        if self.pcl_head is None:
            return torch.tensor(0.0, device=mask_hidden.device)
        return self.pcl_head(mask_hidden, labels)

    # ----------------------------------------------------------------
    #  Training-control helpers
    # ----------------------------------------------------------------
    def freeze_backbone(self):
        """Freeze encoder + LM head parameters (Stage 1)."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.lm_head.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze encoder + LM head parameters (Stage 2)."""
        for p in self.encoder.parameters():
            p.requires_grad = True
        for p in self.lm_head.parameters():
            p.requires_grad = True

    def get_param_groups(
        self,
        base_lr: float,
        head_lr_mult: float = 5.0,
    ) -> List[Dict]:
        """
        Build optimizer parameter groups with LLRD.

        Groups:
          - backbone layers 0-11:  base_lr × llrd_decay^(11-layer)
          - embeddings:            base_lr × llrd_decay^12
          - lm_head:               base_lr × head_lr_mult
          - heads (PCL, T-CLN):    base_lr × head_lr_mult
        """
        c = self.config
        groups: Dict[str, Dict] = {}

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if name.startswith("encoder."):
                # Backbone parameters — apply LLRD
                if not c.use_llrd:
                    key = "backbone"
                    lr = base_lr
                elif "embeddings" in name:
                    key = "embeddings"
                    lr = base_lr * (c.llrd_decay ** 12)
                else:
                    layer_match = re.search(r"layer\.(\d+)", name)
                    if layer_match:
                        layer_num = int(layer_match.group(1))
                        key = f"layer_{layer_num}"
                        lr = base_lr * (c.llrd_decay ** (11 - layer_num))
                    else:
                        key = "encoder_other"
                        lr = base_lr
            elif name.startswith("lm_head."):
                # Pre-trained MLM head — moderate LR
                key = "lm_head"
                lr = base_lr * head_lr_mult
            else:
                # New modules: PCL prototypes, T-CLN
                key = "heads"
                lr = base_lr * head_lr_mult

            if key not in groups:
                groups[key] = {
                    "params": [],
                    "lr": lr,
                    "weight_decay": c.weight_decay,
                }
            groups[key]["params"].append(param)

        return list(groups.values())

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
