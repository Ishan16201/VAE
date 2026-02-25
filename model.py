import torch
import torch.nn as nn
from torch import Tensor
import dataclasses
from typing import Tuple, Optional
import numpy as np

@dataclasses.dataclass
class FinancialVAEConfig:
    """
    Hyperparameters for the Financial VAE.
    """
    n_assets: int
    window_size: int
    latent_dim: int
    hidden_dim: int
    n_heads: int
    beta: float = 1.0
    dropout: float = 0.1

class FinancialDecoder(nn.Module):
    """
    Generative decoder for multi-asset time-series reconstruction.
    """
    def __init__(self, config: FinancialVAEConfig):
        super().__init__()
        self.config = config
        
        # Stage 1: 3-Layer MLP
        self.mlp = nn.Sequential(
            nn.Linear(config.latent_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim * 2),
            nn.LayerNorm(config.hidden_dim * 2),
            nn.GELU(),
            nn.Linear(config.hidden_dim * 2, config.window_size * config.n_assets)
        )
        
        # Stage 2: Temporal Convolutional Block (Per-Asset)
        self.tcn = nn.Conv1d(
            in_channels=1, 
            out_channels=1, 
            kernel_size=3, 
            padding=1
        )
        self.final_proj = nn.Linear(config.window_size * config.n_assets, config.window_size * config.n_assets)

    def forward(self, z: Tensor) -> Tensor:
        B = z.shape[0]
        T, A = self.config.window_size, self.config.n_assets
        
        h = self.mlp(z)
        x_hat_flat = h.view(B, A, T)
        
        # Per-Asset TCN
        x_res = x_hat_flat.view(B * A, 1, T)
        x_conv = self.tcn(x_res)
        
        x_hat = (x_res + x_conv).view(B, T, A)
        x_hat = self.final_proj(x_hat.reshape(B, -1)).view(B, T, A)
        
        return x_hat

class TemporalEncoder(nn.Module):
    """
    Hierarchical Encoder: LSTM (Temporal) + Attention (Cross-Asset).
    """
    def __init__(self, config: FinancialVAEConfig):
        super().__init__()
        self.config = config
        
        self.temporal_lstm = nn.LSTM(
            input_size=1, 
            hidden_size=config.hidden_dim,
            batch_first=True
        )
        
        self.cross_asset_attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.n_heads,
            dropout=config.dropout,
            batch_first=True
        )
        self.layer_norm = nn.LayerNorm(config.hidden_dim)
        
        self.fc_mu = nn.Linear(config.n_assets * config.hidden_dim, config.latent_dim)
        self.fc_log_var = nn.Linear(config.n_assets * config.hidden_dim, config.latent_dim)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        B, T, A = x.shape
        x_reshaped = x.permute(0, 2, 1).reshape(B * A, T, 1)
        
        _, (h_n, _) = self.temporal_lstm(x_reshaped)
        h_assets = h_n.squeeze(0).view(B, A, self.config.hidden_dim)
        
        attn_out, _ = self.cross_asset_attention(h_assets, h_assets, h_assets)
        h_attended = self.layer_norm(h_assets + attn_out)
        
        flattened = h_attended.reshape(B, A * self.config.hidden_dim)
        mu = self.fc_mu(flattened)
        log_var = self.fc_log_var(flattened)
        log_var = torch.clamp(log_var, min=-10.0, max=2.0)
        
        return mu, log_var

class FinancialVAE(nn.Module):
    def __init__(self, config: FinancialVAEConfig):
        super().__init__()
        self.config = config
        self.encoder = TemporalEncoder(config)
        self.decoder = FinancialDecoder(config)
        self.nu_raw = nn.Parameter(torch.tensor(0.0))

    @torch.jit.export
    def reparameterize(self, mu: Tensor, log_var: Tensor) -> Tensor:
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(mu)
            return mu + eps * std
        return mu

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        x_hat = self.decoder(z)
        return x_hat, mu, log_var

    def compute_elbo(self, x: Tensor, x_hat: Tensor, mu: Tensor, log_var: Tensor, likelihood: str = "gaussian") -> Tensor:
        B = x.shape[0]
        if likelihood == "gaussian":
            recon_loss = nn.functional.mse_loss(x_hat, x, reduction='sum') / B
        elif likelihood == "student-t":
            nu = 2.1 + 27.9 * torch.sigmoid(self.nu_raw)
            diff = (x - x_hat)**2
            term1 = torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2)
            term2 = -0.5 * torch.log(torch.tensor(np.pi) * nu)
            term3 = -0.5 * (nu + 1) * torch.log(1 + diff / nu)
            recon_loss = -(term1 + term2 + term3).sum() / B
        else:
            raise ValueError(f"Unknown likelihood: {likelihood}")

        kl_div = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / B
        return recon_loss + self.config.beta * kl_div
