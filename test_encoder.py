import torch
import pytest
from model import TemporalEncoder, FinancialVAEConfig

def test_encoder_shapes():
    """
    Validates TemporalEncoder shapes and numerical integrity.
    Parameters: B=32, T=60, A=20, hidden_dim=128, latent_dim=16, n_heads=4.
    """
    B, T, A = 32, 60, 20
    hidden_dim = 128
    latent_dim = 16
    n_heads = 4
    
    config = FinancialVAEConfig(
        n_assets=A,
        window_size=T,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        n_heads=n_heads
    )
    
    encoder = TemporalEncoder(config)
    
    # Mock input: (B, T, A)
    x = torch.randn(B, T, A)
    
    mu, log_var = encoder(x)
    
    # Assert Correct Output Shapes
    assert mu.shape == (B, latent_dim), f"Expected mu shape {(B, latent_dim)}, got {mu.shape}"
    assert log_var.shape == (B, latent_dim), f"Expected log_var shape {(B, latent_dim)}, got {log_var.shape}"
    
    # Check for NaN / Inf
    assert not torch.isnan(mu).any(), "NaN found in mu"
    assert not torch.isinf(mu).any(), "Inf found in mu"
    assert not torch.isnan(log_var).any(), "NaN found in log_var"
    assert not torch.isinf(log_var).any(), "Inf found in log_var"
    
    # Check exp(log_var) is strictly positive and finite
    std = torch.exp(0.5 * log_var)
    assert (std > 0).all(), "Variance must be strictly positive"
    assert torch.isfinite(std).all(), "Variance must be finite"
    
    # Verify clamping works (log_var range [-10, 2])
    assert (log_var >= -10.0).all(), "Clamping failed: log_var < -10"
    assert (log_var <= 2.0).all(), "Clamping failed: log_var > 2"
    
    print("test_encoder_shapes passed!")

if __name__ == "__main__":
    test_encoder_shapes()
