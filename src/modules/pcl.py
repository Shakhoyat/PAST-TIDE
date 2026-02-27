"""
Prototypical Contrastive Learning (PCL) Module
===============================================
Replaces SupCon from v22.  SupCon fails at batch_size=8 because the
gradient quality depends on the number of in-batch negatives (~5.3 expected).

PCL contrasts each sample against K *learnable class prototypes* rather
than other batch samples.  The denominator always has K=3 terms regardless
of batch size, making it stable even at batch_size=1.

    L_pcl = -log( exp(sim(h, p_y)/τ) / Σ_j exp(sim(h, p_j)/τ) )

where:
    h   = L2-normalized [MASK] hidden state
    p_y = L2-normalized prototype for the true class y
    p_j = L2-normalized prototype for class j
    τ   = temperature scalar

This is mathematically equivalent to a cosine-similarity cross-entropy,
but with prototypes serving as *virtual class anchors* that are trained
end-to-end alongside the encoder.

Reference: Li et al. (2021) "Prototypical Contrastive Learning of
           Unsupervised Representations" (ICLR)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypicalContrastiveHead(nn.Module):
    """
    Learnable class prototypes + contrastive loss.

    Parameters
    ----------
    num_classes : int
        Number of stance classes (3).
    hidden_dim : int
        Dimension of the encoder hidden states (768 for mDeBERTa-base).
    temperature : float
        Softmax temperature for cosine similarity (default 0.1).
    """

    def __init__(
        self,
        num_classes: int = 3,
        hidden_dim: int = 768,
        temperature: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.temperature = temperature

        # Learnable class prototypes: [K, H]
        # Initialized with small random values; the encoder gradients
        # will push them toward meaningful class centroids.
        self.prototypes = nn.Parameter(
            torch.randn(num_classes, hidden_dim) * 0.02
        )

    def forward(
        self,
        hidden: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute prototypical contrastive loss.

        Parameters
        ----------
        hidden : Tensor [B, H]
            Hidden states (e.g., [MASK] embeddings).
        labels : Tensor [B]
            Ground-truth class indices.

        Returns
        -------
        loss : scalar Tensor
        """
        # L2-normalize embeddings and prototypes
        h = F.normalize(hidden, dim=-1)          # [B, H]
        p = F.normalize(self.prototypes, dim=-1)  # [K, H]

        # Cosine similarity scaled by temperature
        # sim[i, j] = cos(h_i, p_j) / τ
        sim = torch.mm(h, p.t()) / self.temperature  # [B, K]

        # Standard cross-entropy against the prototype "classes"
        loss = F.cross_entropy(sim, labels)
        return loss

    @torch.no_grad()
    def get_prototype_norms(self) -> torch.Tensor:
        """Return L2 norms of each prototype (for logging)."""
        return self.prototypes.norm(dim=-1)

    @torch.no_grad()
    def predict_from_prototypes(
        self,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        """
        Classify samples by nearest prototype (cosine similarity).
        Useful as an auxiliary prediction method during analysis.

        Parameters
        ----------
        hidden : Tensor [B, H]

        Returns
        -------
        preds : Tensor [B]  predicted class indices.
        """
        h = F.normalize(hidden, dim=-1)
        p = F.normalize(self.prototypes, dim=-1)
        sim = torch.mm(h, p.t())  # [B, K]
        return sim.argmax(dim=-1)
