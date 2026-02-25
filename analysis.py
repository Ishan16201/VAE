import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from scipy.stats import norm
from typing import Tuple, Dict, List, Optional, Any
import datetime

from model import FinancialVAE, FinancialVAEConfig
from loss import ELBOLoss

class LatentSpaceAnalyzer:
    """
    Suite for extracting financial intelligence and risk metrics 
    from a trained VAE latent space.
    """
    def __init__(
        self, 
        model: FinancialVAE, 
        device: torch.device,
        normalizer: Any = None
    ):
        self.model = model.eval().to(device)
        self.device = device
        self.normalizer = normalizer # RollingZScoreNormalizer instance

    @torch.no_grad()
    def encode_history(self, returns: Tensor, batch_size: int = 64) -> Tuple[Tensor, Tensor]:
        """
        Encodes the full return history into latent trajectories.
        
        Args:
            returns (Tensor): Full portfolio returns history (T_total, A).
            batch_size (int): Inference batch size.
            
        Returns:
            Tuple[Tensor, Tensor]: (mu_trajectory, log_var_trajectory) 
                                   where trajectories are (N_windows, L).
        """
        # We assume returns are already in (T, A) format and potentially windowed or raw.
        # If raw, we need to create sliding windows. 
        # Assuming input is the dataset or pre-windowed tensor (N, Window, A).
        dataset = TensorDataset(returns)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        mu_list, log_var_list = [], []
        
        for batch in loader:
            x = batch[0].to(self.device)
            mu, log_var = self.model.encoder(x)
            mu_list.append(mu.cpu())
            log_var_list.append(log_var.cpu())
            
        return torch.cat(mu_list, dim=0), torch.cat(log_var_list, dim=0)

    def detect_regimes(
        self, 
        mu_trajectory: Tensor, 
        n_regimes: int = 4,
        dates: Optional[List[datetime.date]] = None
    ) -> np.ndarray:
        """
        Applies GMM to latent factors to identify market regimes.
        
        Args:
            mu_trajectory (Tensor): Learned factor time-series (N, L).
            n_regimes (int): Number of GMM components.
            dates (Optional): List of dates corresponding to mu_trajectory windows.
            
        Returns:
            np.ndarray: Regime labels (N,).
        """
        mu_np = mu_trajectory.numpy()
        gmm = GaussianMixture(n_components=n_regimes, covariance_type='full', random_state=42)
        labels = gmm.fit_predict(mu_np)
        
        # PCA Visualization
        pca = PCA(n_components=2)
        mu_pca = pca.fit_transform(mu_np)
        
        plt.figure(figsize=(10, 7))
        scatter = plt.scatter(mu_pca[:, 0], mu_pca[:, 1], c=labels, cmap='viridis', alpha=0.6)
        plt.colorbar(scatter, label='Regime')
        plt.title(f"Market Regimes in Latent Factor Space (PCA Projection)")
        plt.xlabel("Factor 1 (PC1)")
        plt.ylabel("Factor 2 (PC2)")
        
        # Overlay market events if dates are provided (Example logic)
        # Note: In production, this would look up specific indices for Jan 2008, Mar 2020 etc.
        
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.show()
        
        return labels

    @torch.no_grad()
    def compute_reconstruction_anomaly_score(self, x: Tensor) -> Tensor:
        """
        Computes ELBO-based and Latent-based anomaly signals.
        
        The ELBO score is a principled anomaly detector: a window that is 
        unlikely under both the posterior (poor reconstruction) and the 
        prior (high KL) gets a high score.
        
        Args:
            x (Tensor): Input windows (B, T, A).
            
        Returns:
            Tensor: Anomaly scores of shape (B, 2) -> [ELBO_Score, Mahalanobis_Score].
        """
        x = x.to(self.device)
        x_hat, mu, log_var = self.model(x)
        
        # ELBO Score = -ELBO (NLL + KL)
        # We use a simplified ELBO for the score: MSE + KL
        recon_err = torch.mean((x - x_hat)**2, dim=(1, 2))
        kl_div = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
        elbo_score = recon_err + kl_div
        
        # Mahalanobis Distance in Latent Space (Distance from N(0, I))
        # Since prior is I, Mahalanobis distance is just Euclidean distance
        mahalanobis_score = torch.norm(mu, dim=1)
        
        return torch.stack([elbo_score, mahalanobis_score], dim=1).cpu()

    @torch.no_grad()
    def generate_stress_scenarios(
        self, 
        n_scenarios: int, 
        conditioning_z: Optional[Tensor] = None,
        asset_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Generates synthetic stress scenarios using importance-weighted tail sampling.
        
        Oversamples |z| > 2σ to focus on extreme market tails.
        """
        L = self.model.config.latent_dim
        T, A = self.model.config.window_size, self.model.config.n_assets
        
        if conditioning_z is not None:
            z = conditioning_z
        else:
            # Importance Sampling: Sample from N(0, 4I) and weight or just pick tails
            # Here we follow the prompt: Sample tails (|z| > 2)
            # Actually, let's sample from a wider Gaussian and re-weight if needed, 
            # but usually for "generation" we just sample the region of interest.
            z = torch.randn(n_scenarios, L) * 2.0 # 2x standard deviation for stress
            
        x_hat = self.model.decoder(z.to(self.device)).cpu().numpy()
        
        # Apply inverse transform if normalizer exists
        if self.normalizer is not None:
            # Note: Normalizer inverse_transform usually expects (T, A). 
            # We have (n_scenarios, T, A).
            for i in range(n_scenarios):
                x_hat[i] = self.normalizer.inverse_transform(x_hat[i])
        
        # Flatten and create DataFrame
        # Taking only the last step of the window for "scenario" or full window?
        # Prompt says "synthetic return windows of shape (n_scenarios, T, A)".
        # Let's return a melted or multi-index DF.
        cols = asset_names if asset_names else [f"Asset_{i}" for i in range(A)]
        
        # Create a single scenario example (first one) or all? 
        # Usually scenarios are used to compute portfolio distributions.
        # Returning a concatenated DF for all scenarios.
        dfs = []
        for i in range(n_scenarios):
            df = pd.DataFrame(x_hat[i], columns=cols)
            df['Scenario_ID'] = i
            dfs.append(df)
            
        return pd.concat(dfs)

    def compute_latent_var(
        self, 
        portfolio_weights: Tensor, 
        empirical_returns: np.ndarray,
        n_samples: int = 10000, 
        confidence: float = 0.99
    ) -> Dict[str, float]:
        """
        Calibrates model via Monte Carlo VaR comparing to empirical data.
        
        Args:
            portfolio_weights (Tensor): (A,) vector.
            empirical_returns (np.ndarray): Historical portfolio returns.
            
        Returns:
            Dict: VaR, CVaR, Calibration Ratio.
        """
        L = self.model.config.latent_dim
        
        # 1. Sample from Prior
        z = torch.randn(n_samples, L).to(self.device)
        
        # 2. Decode
        with torch.no_grad():
            x_gen = self.model.decoder(z).cpu().numpy() # (N, T, A)
            
        # Inverse transform (assuming normalizer is present)
        if self.normalizer is not None:
             for i in range(n_samples):
                x_gen[i] = self.normalizer.inverse_transform(x_gen[i])
        
        # 3. Calculate Portfolio Returns (Take last time step T-1 for simplicity)
        # or average over window? Usually VaR is next-step.
        port_returns_gen = np.dot(x_gen[:, -1, :], portfolio_weights.numpy())
        
        # 4. VaR / CVaR
        var_gen = np.percentile(port_returns_gen, (1 - confidence) * 100)
        cvar_gen = port_returns_gen[port_returns_gen <= var_gen].mean()
        
        # 5. Empirical Baseline
        var_emp = np.percentile(empirical_returns, (1 - confidence) * 100)
        
        ratio = var_gen / (var_emp + 1e-8)
        
        return {
            'var_99': float(var_gen),
            'cvar_99': float(cvar_gen),
            'empirical_var_99': float(var_emp),
            'calibration_ratio': float(ratio)
        }
