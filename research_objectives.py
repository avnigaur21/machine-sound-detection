"""Lightweight objectives for the MERL + Feature Exchange extension.

All modules operate on the existing 256-D FFT/STFT branch embeddings.  They do
not create a second acoustic backbone or change the downstream MERL embedding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingReconstruction(nn.Module):
    """Bottleneck autoencoder for the original 512-D MERL embedding."""

    def __init__(self, embedding_dim=512, bottleneck_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(embedding_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, embedding_dim),
        )

    def forward(self, embedding):
        return self.decoder(self.encoder(embedding))


class AttentionUnmixer(nn.Module):
    """Recover two sources from randomized token mixing and low-rate context.

    The mixed stream uses a fresh permutation and Bernoulli source choice for
    every sample.  The separator receives only pooled source summaries (not
    source token targets or origin masks) to make the otherwise underdetermined
    separation problem identifiable.
    """

    def __init__(self, embedding_dim=512, num_tokens=32, model_dim=64, heads=4):
        super().__init__()
        if embedding_dim % num_tokens != 0:
            raise ValueError("embedding_dim must be divisible by num_tokens")
        self.embedding_dim = embedding_dim
        self.num_tokens = num_tokens
        self.token_dim = embedding_dim // num_tokens
        self.input_proj = nn.Linear(self.token_dim, model_dim)
        self.position = nn.Parameter(torch.randn(1, num_tokens, model_dim) * 0.02)
        self.source_queries = nn.Parameter(torch.randn(1, 2, num_tokens, model_dim) * 0.02)
        self.context_proj = nn.Linear(self.token_dim, model_dim)
        self.attention = nn.MultiheadAttention(model_dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(model_dim)
        self.output = nn.Sequential(
            nn.Linear(num_tokens * model_dim, embedding_dim),
        )

    def _tokens(self, embedding):
        return embedding.reshape(embedding.shape[0], self.num_tokens, self.token_dim)

    def mix_pair(self, source_a, source_b):
        """Randomly select source tokens and return non-target context summaries."""
        tokens_a = self._tokens(source_a)
        tokens_b = self._tokens(source_b)
        permutation = torch.argsort(torch.rand(
            source_a.shape[0], self.num_tokens, device=source_a.device
        ), dim=1)
        choice = torch.randint(
            0, 2, (source_a.shape[0], self.num_tokens), device=source_a.device
        )
        choice = torch.gather(choice, 1, permutation)
        shuffled_a = torch.gather(tokens_a, 1, permutation.unsqueeze(-1).expand_as(tokens_a))
        shuffled_b = torch.gather(tokens_b, 1, permutation.unsqueeze(-1).expand_as(tokens_b))
        mixed = torch.where(choice.unsqueeze(-1).bool(), shuffled_b, shuffled_a)
        context = torch.stack((tokens_a.mean(1), tokens_b.mean(1)), dim=1)
        return mixed, context

    def forward(self, mixed_tokens, source_context):
        memory = self.input_proj(mixed_tokens) + self.position
        batch = memory.shape[0]
        query = self.source_queries.expand(batch, -1, -1, -1)
        query = query + self.context_proj(source_context).unsqueeze(2)
        outputs = []
        for source_query in query.unbind(dim=1):
            attended, _ = self.attention(source_query, memory, memory, need_weights=False)
            outputs.append(self.output(self.norm(attended).reshape(batch, -1)))
        return torch.stack(outputs, dim=1)


class TokenMLPSeparator(nn.Module):
    """Non-attention token separator used as the E3 diagnostic baseline."""

    def __init__(self, embedding_dim=512, num_tokens=32, hidden_dim=128):
        super().__init__()
        if embedding_dim % num_tokens != 0:
            raise ValueError("embedding_dim must be divisible by num_tokens")
        self.num_tokens = num_tokens
        self.token_dim = embedding_dim // num_tokens
        self.network = nn.Sequential(
            nn.Linear(num_tokens * self.token_dim + 2 * self.token_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * embedding_dim),
        )

    def forward(self, mixed_tokens, source_context):
        flat = torch.cat((mixed_tokens.flatten(1), source_context.flatten(1)), dim=1)
        return self.network(flat).reshape(mixed_tokens.shape[0], 2, -1)


class BranchSimilarity(nn.Module):
    """Barlow-Twins-style cross-correlation between same-recording branches."""

    def __init__(self, branch_dim=256, projection_dim=128, off_diagonal_weight=0.005):
        super().__init__()
        self.project_fft = nn.Sequential(nn.Linear(branch_dim, projection_dim), nn.BatchNorm1d(projection_dim))
        self.project_stft = nn.Sequential(nn.Linear(branch_dim, projection_dim), nn.BatchNorm1d(projection_dim))
        self.off_diagonal_weight = off_diagonal_weight

    @staticmethod
    def off_diagonal(matrix):
        n, m = matrix.shape
        if n != m:
            raise ValueError("cross-correlation matrix must be square")
        return matrix.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def forward(self, fft_embedding, stft_embedding):
        z_fft = self.project_fft(fft_embedding)
        z_stft = self.project_stft(stft_embedding)
        z_fft = (z_fft - z_fft.mean(0)) / (z_fft.std(0, unbiased=False) + 1e-6)
        z_stft = (z_stft - z_stft.mean(0)) / (z_stft.std(0, unbiased=False) + 1e-6)
        correlation = z_fft.T @ z_stft / z_fft.shape[0]
        diagonal = torch.diagonal(correlation)
        return (diagonal - 1).pow(2).mean() + self.off_diagonal_weight * self.off_diagonal(correlation).pow(2).mean()


class CrossSampleStructuralSimilarity(nn.Module):
    """Match token-structure of paired normal samples without matching values."""

    def __init__(self, embedding_dim=512, num_tokens=32, variance_floor=0.05):
        super().__init__()
        if embedding_dim % num_tokens != 0:
            raise ValueError("embedding_dim must be divisible by num_tokens")
        self.num_tokens = num_tokens
        self.token_dim = embedding_dim // num_tokens
        self.variance_floor = variance_floor

    def forward(self, embedding, machine_ids=None):
        tokens = embedding.reshape(embedding.shape[0], self.num_tokens, self.token_dim)
        tokens = F.normalize(tokens, dim=-1)
        gram = torch.bmm(tokens, tokens.transpose(1, 2))
        pair = torch.roll(torch.arange(embedding.shape[0], device=embedding.device), 1)
        if machine_ids is not None:
            valid = machine_ids == machine_ids[pair]
            if not torch.any(valid):
                return embedding.new_zeros(())
        else:
            valid = torch.ones(embedding.shape[0], dtype=torch.bool, device=embedding.device)
        structural = F.mse_loss(gram[valid], gram[pair][valid])
        std = embedding.std(dim=0, unbiased=False)
        diversity = F.relu(self.variance_floor - std).mean()
        return structural + 0.05 * diversity


def reconstruction_loss(original, reconstructed):
    return F.mse_loss(reconstructed, original.detach())


def unmixing_loss(source_a, source_b, reconstructed):
    return F.mse_loss(reconstructed[:, 0], source_a.detach()) + F.mse_loss(reconstructed[:, 1], source_b.detach())
