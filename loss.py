import torch
import torch.nn as nn
from torch import Tensor
import numpy as np
from typing import Tuple, Dict, List, Optional

class ELBOLoss(nn.Module):
    """
    Operationally robust ELBO Loss module for Financial VAEs.
    Implements KL Annealing and Free Bits to prevent posterior collapse.
    """
    def __init__(
        self,
        beta_init: float = 0.0,
        beta_max: float = 1.0,
        warmup_steps: int = 1000,
        free_bits: float = 0.1,
        schedule: str = 'linear_warmup',
        n_cycles: int = 4,
        cyclical_ratio: float = 0.5
    ):
        super().__init__()
        self.beta_init = beta_init
        self.beta_max = beta_max
        self.warmup_steps = warmup_steps
        self.free_bits = free_bits
        self.schedule = schedule
        self.n_cycles = n_cycles
        self.cyclical_ratio = cyclical_ratio

    def get_beta(self, step: int) -> float:
        """
        Calculates the KL scaling factor based on the choosing schedule.
        """
        if self.schedule == 'constant':
            return self.beta_max
        
        if self.schedule == 'linear_warmup':
            if step >= self.warmup_steps:
                return self.beta_max
            return self.beta_init + (self.beta_max - self.beta_init) * (step / self.warmup_steps)
            
        if self.schedule == 'cyclical':
            cycle_len = self.warmup_steps // self.n_cycles
            step_in_cycle = step % cycle_len
            
            # Linear increase during the first part of the cycle, then constant at beta_max
            warmup_len = int(cycle_len * self.cyclical_ratio)
            if step_in_cycle < warmup_len:
                return self.beta_init + (self.beta_max - self.beta_init) * (step_in_cycle / warmup_len)
            return self.beta_max
            
        return self.beta_max

    def forward(
        self,
        x: Tensor,
        x_hat: Tensor,
        mu: Tensor,
        log_var: Tensor,
        step: int,
        likelihood_mode: str = 'gaussian',
        nu_raw: Optional[Tensor] = None
    ) -> Tuple[Tensor, Dict[str, any]]:
        """
        Returns scalar ELBO loss and diagnostic metrics.
        
        Args:
            x: Ground truth (B, T, A).
            x_hat: Reconstruction (B, T, A).
            mu: Latent mean (B, L).
            log_var: Latent log variance (B, L).
            step: Global training step.
            likelihood_mode: 'gaussian' or 'student_t'.
            nu_raw: Raw learnable parameter for Student-t degrees of freedom.
        """
        B = x.shape[0]
        
        # --- 1. Reconstruction Loss ---
        # Reduction: SUM over assets and time, MEAN over batch.
        # Justification: Gradient magnitude should be independent of batch size but 
        # sensitive to window length (T) and asset universe (A) to maintain reconstruction fidelity.
        if likelihood_mode == 'gaussian':
            recon_loss = nn.functional.mse_loss(x_hat, x, reduction='sum') / B
        elif likelihood_mode == 'student_t':
            if nu_raw is None:
                raise ValueError("nu_raw is required for student_t likelihood")
            nu = 2.1 + 27.9 * torch.sigmoid(nu_raw)
            diff = (x - x_hat)**2
            term1 = torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2)
            term2 = -0.5 * torch.log(torch.tensor(np.pi, device=x.device) * nu)
            term3 = -0.5 * (nu + 1) * torch.log(1 + diff / nu)
            recon_loss = -(term1 + term2 + term3).sum() / B
        else:
            raise ValueError(f"Unknown likelihood mode: {likelihood_mode}")

        # --- 2. KL Divergence with Free Bits ---
        # Formula: KL = -0.5 * (1 + log_var - mu^2 - exp(log_var))
        # Compute per-dimension and per-batch first.
        kl_per_dim_batch = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
        
        # Mean over batch to get per-dimension KL.
        kl_per_dim = kl_per_dim_batch.mean(dim=0)
        
        # Apply Free Bits: max(target, KL_j)
        # This prevents any single dimension from collapsing to 0 KL and disappearing.
        kl_per_dim_free = torch.clamp(kl_per_dim, min=self.free_bits)
        
        kl_total = kl_per_dim_free.sum()
        
        # --- 3. Combined Loss & Beta ---
        beta = self.get_beta(step)
        loss = recon_loss + beta * kl_total
        
        # --- 4. Diagnostics ---
        active_mask = kl_per_dim > 0.1
        n_active_dims = active_mask.sum().item()
        
        diagnostics = {
            'loss': loss.item(),
            'reconstruction_loss': recon_loss.item(),
            'kl_total': kl_total.item(),
            'kl_raw': kl_per_dim.sum().item(),
            'kl_per_dim': kl_per_dim.detach().cpu().numpy().tolist(),
            'beta': beta,
            'n_active_dims': int(n_active_dims)
        }
        
        return loss, diagnostics
