"""Low-dimensional diffusion policy components for teleoperation datasets."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings."""
    half = dim // 2
    exponent = -math.log(max_period) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(half, 1)
    frequencies = torch.exp(exponent)
    args = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class ActionDiffusionTransformer(nn.Module):
    """Transformer denoiser over fixed-length action chunks."""

    def __init__(
        self,
        action_dim: int,
        observation_horizon: int,
        observation_dim: int,
        action_horizon: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.observation_horizon = observation_horizon
        self.observation_dim = observation_dim
        self.action_horizon = action_horizon
        self.hidden_dim = hidden_dim

        condition_dim = observation_horizon * observation_dim
        self.condition_mlp = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.position_embedding = nn.Parameter(torch.zeros(1, action_horizon, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(hidden_dim, action_dim)

    def forward(self, noisy_actions: torch.Tensor, timesteps: torch.Tensor, observations: torch.Tensor) -> torch.Tensor:
        batch_size, horizon, _ = noisy_actions.shape
        if horizon != self.action_horizon:
            raise ValueError(f"Expected action horizon {self.action_horizon}, got {horizon}")

        observations = observations.reshape(batch_size, -1)
        condition = self.condition_mlp(observations)
        time_embedding = self.time_mlp(timestep_embedding(timesteps, self.hidden_dim))

        tokens = self.action_proj(noisy_actions) + self.position_embedding[:, :horizon]
        tokens = tokens + condition.unsqueeze(1) + time_embedding.unsqueeze(1)
        encoded = self.encoder(tokens)
        return self.output_proj(encoded)


class GaussianDiffusion1D:
    """Minimal DDPM scheduler for fixed-horizon action chunks."""

    def __init__(self, num_steps: int, device: torch.device | str):
        if num_steps < 2:
            raise ValueError("num_steps must be at least 2")
        self.num_steps = num_steps
        self.device = torch.device(device)

        betas = torch.linspace(1.0e-4, 2.0e-2, num_steps, dtype=torch.float32, device=self.device)
        alphas = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)
        alpha_cumprod_prev = torch.cat([torch.ones(1, device=self.device), alpha_cumprod[:-1]], dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_cumprod = alpha_cumprod
        self.alpha_cumprod_prev = alpha_cumprod_prev
        self.sqrt_alpha_cumprod = torch.sqrt(alpha_cumprod)
        self.sqrt_one_minus_alpha_cumprod = torch.sqrt(1.0 - alpha_cumprod)
        self.posterior_variance = betas * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod)

    def sample_timesteps(self, batch_size: int) -> torch.Tensor:
        return torch.randint(0, self.num_steps, (batch_size,), device=self.device, dtype=torch.long)

    def add_noise(self, clean_actions: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        scale = _expand_to_batch(self.sqrt_alpha_cumprod[timesteps], clean_actions)
        noise_scale = _expand_to_batch(self.sqrt_one_minus_alpha_cumprod[timesteps], clean_actions)
        return scale * clean_actions + noise_scale * noise

    @torch.no_grad()
    def sample(self, model: nn.Module, observations: torch.Tensor, action_shape: tuple[int, int, int]) -> torch.Tensor:
        noisy = torch.randn(action_shape, device=self.device)
        for step in reversed(range(self.num_steps)):
            timesteps = torch.full((action_shape[0],), step, device=self.device, dtype=torch.long)
            predicted_noise = model(noisy, timesteps, observations)

            alpha_t = _expand_to_batch(self.alphas[timesteps], noisy)
            beta_t = _expand_to_batch(self.betas[timesteps], noisy)
            sqrt_one_minus_alpha_cumprod_t = _expand_to_batch(self.sqrt_one_minus_alpha_cumprod[timesteps], noisy)

            mean = (noisy - beta_t * predicted_noise / sqrt_one_minus_alpha_cumprod_t) / torch.sqrt(alpha_t)
            if step > 0:
                posterior_variance_t = _expand_to_batch(self.posterior_variance[timesteps], noisy)
                noisy = mean + torch.sqrt(torch.clamp(posterior_variance_t, min=1.0e-12)) * torch.randn_like(noisy)
            else:
                noisy = mean
        return noisy


def _expand_to_batch(values: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    while values.ndim < target.ndim:
        values = values.unsqueeze(-1)
    return values
