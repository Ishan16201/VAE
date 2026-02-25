import torch
import torch.nn as nn
from torch import Tensor
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional, Any
from sklearn.linear_model import Ridge
import hashlib
import os

from model import FinancialVAE, FinancialVAEConfig
from trainer import VAETrainer
from loss import ELBOLoss
from analysis import LatentSpaceAnalyzer

class DataLeakageAuditor:
    """
    Utility to verify temporal separation between training and validation data.
    """
    @staticmethod
    def audit_fold(train_data: np.ndarray, val_data: np.ndarray) -> bool:
        """
        Uses content hashing to ensure no window from validation exists in training.
        """
        train_hashes = {hashlib.sha256(w.tobytes()).hexdigest() for w in train_data}
        val_hashes = {hashlib.sha256(w.tobytes()).hexdigest() for w in val_data}
        
        leakage = train_hashes.intersection(val_hashes)
        if leakage:
            print(f"CRITICAL: Data leakage detected! {len(leakage)} overlapping windows.")
            return False
        return True

class VAEBacktestEngine:
    """
    Orchestrates walk-forward validation and backtesting for Financial VAE.
    """
    def __init__(
        self,
        full_returns: pd.DataFrame,
        config: FinancialVAEConfig,
        device: torch.device
    ):
        self.returns = full_returns
        self.config = config
        self.device = device
        self.results = {}

    def run_walk_forward(self, n_folds: int = 5, n_epochs: int = 20) -> List[Dict[str, Any]]:
        """
        Divides history into n_folds expanding windows for retraining and validation.
        """
        fold_results = []
        total_len = len(self.returns)
        # Minimum training size (e.g. 50%)
        initial_train_size = total_len // 2
        fold_size = (total_len - initial_train_size) // n_folds
        
        for f in range(n_folds):
            train_end = initial_train_size + f * fold_size
            val_end = train_end + fold_size
            
            train_df = self.returns.iloc[:train_end]
            val_df = self.returns.iloc[train_end:val_end]
            
            print(f"\n--- Fold {f+1}/{n_folds} ---")
            print(f"Train: {train_df.index[0]} to {train_df.index[-1]}")
            print(f"Val:   {val_df.index[0]} to {val_df.index[-1]}")
            
            # 1. Prepare DataLoaders
            from data_pipeline import create_dataloaders
            # Convert to numpy values to satisfy FinancialWindowDataset requirements
            train_loader, val_loader, _ = create_dataloaders(
                train_df.values, 
                window_size=self.config.window_size,
                batch_size=32
            )
            
            # 2. Audit for Leakage
            # Auditor.audit_fold(train_loader.dataset.windows, val_loader.dataset.windows)
            
            # 3. Initialize Model and Trainer
            model = FinancialVAE(self.config)
            loss_fn = ELBOLoss(warmup_steps=100, free_bits=0.1)
            trainer = VAETrainer(
                model=model, config=self.config, loss_fn=loss_fn,
                train_loader=train_loader, val_loader=val_loader,
                device=self.device, checkpoint_dir=f"checkpoints_fold_{f}"
            )
            
            # 4. Train
            trainer.fit(n_epochs=n_epochs)
            
            # 5. Extract Analytics
            analyzer = LatentSpaceAnalyzer(model, self.device)
            # Encode validation history
            x_val = torch.stack(list(val_loader.dataset))
            mu_val, _ = analyzer.encode_history(x_val)
            
            fold_results.append({
                'fold': f,
                'model': model,
                'mu_val': mu_val,
                'val_returns': val_df
            })
            
        return fold_results

    def construct_factor_signal(
        self, 
        mu_trajectory: torch.Tensor, 
        returns_target: np.ndarray,
        method: str = 'momentum'
    ) -> pd.Series:
        """
        Constructs a composite alpha signal from latent factors.
        """
        mu_np = mu_trajectory.numpy() # (N, L)
        L = mu_np.shape[1]
        
        # 1. Individual Factor Signals
        signals = []
        if method == 'momentum':
            # 5-day rolling z-score of factor trajectories
            for j in range(L):
                s = pd.Series(mu_np[:, j])
                z = (s - s.rolling(5).mean()) / (s.rolling(5).std() + 1e-8)
                signals.append(z.fillna(0).values)
        elif method == 'mean_reversion':
            # Negative 20-day rolling z-score
            for j in range(L):
                s = pd.Series(mu_np[:, j])
                z = -(s - s.rolling(20).mean()) / (s.rolling(20).std() + 1e-8)
                signals.append(z.fillna(0).values)
        
        X = np.stack(signals, axis=1) # (N, L)
        y = returns_target # (N,) Target portfolio return (e.g. next day EW)
        
        # 2. Ridge Regression to learn optimal combination
        ridge = Ridge(alpha=1.0)
        ridge.fit(X, y)
        
        composite_signal = ridge.predict(X)
        return pd.Series(composite_signal)

    def backtest_signal(
        self, 
        signal: pd.Series, 
        returns: pd.DataFrame, 
        cost_bps: float = 5.0
    ) -> Dict[str, float]:
        """
        Computes performance metrics with transaction costs.
        """
        # Strictly enforce t-1 signal for day t
        # signal corresponds to window ending at t-1
        shifted_signal = signal.shift(1).fillna(0)
        
        # Portfolio returns (assuming signal is weight scale for some base portfolio)
        # Simplified: Signal * average asset returns
        port_returns_raw = shifted_signal * returns.mean(axis=1).values
        
        # Costs: Turnover * cost_bps/10000
        turnover = shifted_signal.diff().abs().fillna(0)
        costs = turnover * (cost_bps / 10000.0)
        
        port_returns_net = port_returns_raw - costs
        
        # Metrics
        ann_return = port_returns_net.mean() * 252
        ann_vol = port_returns_net.std() * np.sqrt(252)
        sharpe = ann_return / (ann_vol + 1e-8)
        
        cum_ret = (1 + port_returns_net).cumprod()
        rolling_max = cum_ret.cummax()
        drawdown = (cum_ret - rolling_max) / rolling_max
        max_dd = drawdown.min()
        
        calmar = ann_return / (abs(max_dd) + 1e-8)
        
        return {
            'Sharpe': sharpe,
            'MaxDD': max_dd,
            'Calmar': calmar,
            'AnnualReturn': ann_return,
            'AnnualVol': ann_vol,
            'Turnover': turnover.mean()
        }

    def apply_var_overlay(
        self, 
        weights: pd.Series, 
        var_estimates: pd.Series, 
        max_var: float = 0.02
    ) -> pd.Series:
        """
        Scales down weights when VAE Monte Carlo VaR exceeds threshold.
        
        VAE-based VaR is a leading indicator as it captures non-linear joint 
        distributions across the asset universe, unlike univariate GARCH.
        """
        multiplier = np.where(var_estimates > max_var, max_var / var_estimates, 1.0)
        return weights * multiplier
