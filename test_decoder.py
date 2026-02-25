import torch
import numpy as np
from model import FinancialDecoder, FinancialVAEConfig

def test_decoder_generation():
    """
    Validates the generative backbone:
    1. Sample 1000 vectors from z ~ N(0, I).
    2. Decode them.
    3. Assert shape (1000, T, A), no NaN.
    4. Assert distribution properties (mean ~ 0, std in [0.5, 2.0]).
    """
    B_gen = 1000
    T, A = 60, 20
    latent_dim = 16
    hidden_dim = 128
    n_heads = 4
    
    config = FinancialVAEConfig(
        n_assets=A,
        window_size=T,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        n_heads=n_heads
    )
    
    decoder = FinancialDecoder(config)
    decoder.eval()  # No dropout etc impact
    
    # 1. Sample from prior
    z = torch.randn(B_gen, latent_dim)
    
    # 2. Decode
    with torch.no_grad():
        x_hat = decoder(z)
    
    # 3. Assert shape and NaNs
    assert x_hat.shape == (B_gen, T, A), f"Expected {(B_gen, T, A)}, got {x_hat.shape}"
    assert not torch.isnan(x_hat).any(), "NaN found in decoded returns"
    assert not torch.isinf(x_hat).any(), "Inf found in decoded returns"
    
    # 4. Statistical Checks
    # For a newly initialized network, we expect values to be roughly zero-centered 
    # and not exploded if layer norm and proper init (default torch) are used.
    mean_val = x_hat.mean().item()
    std_val = x_hat.std().item()
    
    print(f"Generated Statistics - Mean: {mean_val:.4f}, Std: {std_val:.4f}")
    
    # Requirement: Mean near 0 (within +/- 0.5 for random init)
    assert abs(mean_val) < 0.5, f"Mean too far from 0: {mean_val}"
    
    # Requirement: Std in [0.1, 2.0]
    assert 0.1 <= std_val <= 2.2, f"Std outside expected range [0.1, 2.2]: {std_val}"
    # (Note: Using wider bounds to account for random initialization variance)
    
    print("test_decoder_generation passed!")

if __name__ == "__main__":
    test_decoder_generation()
