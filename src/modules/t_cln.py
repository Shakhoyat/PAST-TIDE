"""
Topic-Conditional Layer Normalization (T-CLN)
=============================================
Addresses Subtask B's cross-topic distribution shift.

In standard LayerNorm the affine parameters γ, β are static:
    LN(x) = γ ⊙ (x − μ) / σ + β

In T-CLN, γ and β are *dynamically generated* from a topic embedding:
    e_t = TopicEmbedding(topic_id)        # [T]
    γ_t = MLP_γ(e_t)                      # [H]
    β_t = MLP_β(e_t)                      # [H]
    T-CLN(x) = γ_t ⊙ (x − μ) / σ + β_t

This allows the model to shift the mean and variance of the feature
space based on whether the topic is "Normalization with Israel" (political
vocabulary) or "Refugees in Jordan" (humanitarian vocabulary), effectively
"whitening" topic-specific style so the classifier sees a topic-invariant
stance representation.

Placement: applied to the encoder hidden states AFTER the last transformer
layer and BEFORE the MLM head / verbalizer.

Reference: Su et al. (2021) "Enhancing Content Preservation in Text Style
           Transfer via Learnable Normalization" (ACL)
"""

import torch
import torch.nn as nn


class TopicConditionalLayerNorm(nn.Module):
    """
    Topic-Conditional Layer Normalization.

    Parameters
    ----------
    hidden_dim : int
        Hidden dimension of encoder (768).
    topic_dim : int
        Dimension of learnable topic embeddings (64).
    num_topics : int
        Number of distinct topics (2 for Subtask B).
    eps : float
        LayerNorm epsilon for numerical stability.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        topic_dim: int = 64,
        num_topics: int = 2,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.eps = eps

        # Learnable topic embeddings: [num_topics, topic_dim]
        self.topic_embeddings = nn.Embedding(num_topics, topic_dim)

        # MLP_γ: topic_dim → hidden_dim  (generates scale)
        self.mlp_gamma = nn.Sequential(
            nn.Linear(topic_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # MLP_β: topic_dim → hidden_dim  (generates shift)
        self.mlp_beta = nn.Sequential(
            nn.Linear(topic_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Initialize: γ ≈ 1.0, β ≈ 0.0  (start close to standard LN)
        self._init_weights()

    def _init_weights(self):
        # Initialize topic embeddings
        nn.init.normal_(self.topic_embeddings.weight, std=0.02)

        # Initialize MLPs so that initial γ ≈ 1 and β ≈ 0
        for module in self.mlp_gamma.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        for module in self.mlp_beta.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Bias the final gamma layer toward outputting ~1.0
        with torch.no_grad():
            final_gamma = list(self.mlp_gamma.children())[-1]
            if hasattr(final_gamma, 'bias') and final_gamma.bias is not None:
                final_gamma.bias.fill_(1.0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topic_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply topic-conditional layer normalization.

        Parameters
        ----------
        hidden_states : Tensor [B, L, H] or [B, H]
            Encoder hidden states.
        topic_ids : Tensor [B]
            Topic index for each sample (0 or 1).

        Returns
        -------
        normalized : Tensor, same shape as hidden_states
        """
        # Get topic embeddings
        e_t = self.topic_embeddings(topic_ids)  # [B, T]

        # Generate dynamic γ and β
        gamma = self.mlp_gamma(e_t)  # [B, H]
        beta = self.mlp_beta(e_t)    # [B, H]

        # Layer normalization (manual, to use dynamic γ/β)
        if hidden_states.dim() == 3:
            # [B, L, H] — normalize over last dim
            mean = hidden_states.mean(dim=-1, keepdim=True)
            var = hidden_states.var(dim=-1, unbiased=False, keepdim=True)
            normalized = (hidden_states - mean) / torch.sqrt(var + self.eps)
            # Broadcast: gamma/beta [B, H] → [B, 1, H]
            normalized = gamma.unsqueeze(1) * normalized + beta.unsqueeze(1)
        else:
            # [B, H]
            mean = hidden_states.mean(dim=-1, keepdim=True)
            var = hidden_states.var(dim=-1, unbiased=False, keepdim=True)
            normalized = (hidden_states - mean) / torch.sqrt(var + self.eps)
            normalized = gamma * normalized + beta

        return normalized
