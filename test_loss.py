import torch
import numpy as np
from loss import ELBOLoss

def test_loss_free_bits():
    """
    Verify that with randomly initialized weights and beta=0, 
    KL_total ≈ 0 does NOT hold because free bits prevents it.
    """
    B, L = 32, 16
    free_bits = 0.5
    loss_fn = ELBOLoss(beta_init=0.0, beta_max=1.0, warmup_steps=1000, free_bits=free_bits)
    
    # Mock data
    x = torch.randn(B, 60, 20)
    x_hat = torch.randn(B, 60, 20)
    mu = torch.randn(B, L) * 0.01  # Near prior
    log_var = torch.randn(B, L) * 0.01 # Near prior
    
    # With beta=0, the loss is just reconstruction, 
    # but the diagnostics should show KL_total >= free_bits * L
    loss, diagnostics = loss_fn(x, x_hat, mu, log_var, step=0)
    
    kl_total = diagnostics['kl_total']
    min_expected_kl = free_bits * L
    
    print(f"KL Total with free_bits={free_bits}: {kl_total:.4f}")
    assert kl_total >= min_expected_kl, f"Free bits failed: KL {kl_total} < {min_expected_kl}"
    assert diagnostics['beta'] == 0.0, "Beta should be 0 at step 0"
    
    print("test_loss_free_bits passed!")

def test_active_dims_monotonicity():
    """
    Verify that n_active_dims increases monotonically during 
    the first 1000 steps of a mock training run.
    """
    B, L = 32, 32
    # Large latent space, some will be active as beta increases
    loss_fn = ELBOLoss(beta_init=0.0, beta_max=1.0, warmup_steps=1000, free_bits=0.1)
    
    x = torch.randn(B, 10, 5)
    x_hat = torch.randn(B, 10, 5)
    
    # Encoder outputs that become progressively more distinct from the prior
    active_dims_history = []
    
    for i in range(0, 1001, 100):
        # Progressively move mu away from 0 to simulate learning
        # (This is a mock, in reality mu comes from the network)
        # We simulate a "learned" mu that has more variance as training progresses
        scale = i / 1000.0
        mu = torch.randn(B, L) * scale
        log_var = torch.randn(B, L) * -scale # Variance decreases (info increases)
        
        _, diagnostics = loss_fn(x, x_hat, mu, log_var, step=i)
        active_dims = diagnostics['n_active_dims']
        active_dims_history.append(active_dims)
        print(f"Step {i}, Beta {diagnostics['beta']:.2f}, Active Dims: {active_dims}")
        
    # Check monotonicity
    is_monotonic = all(x <= y for x, y in zip(active_dims_history, active_dims_history[1:]))
    assert is_monotonic, f"Active dims not monotonic: {active_dims_history}"
    
    print("test_active_dims_monotonicity passed!")

if __name__ == "__main__":
    test_loss_free_bits()
    test_active_dims_monotonicity()
