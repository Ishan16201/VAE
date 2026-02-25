import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, Union
import warnings

def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Computes vectorized log-returns: r_t = log(P_t / P_{t-1}).
    
    Handles NaN values via forward-filling and drops the first NaN row.
    Raises a warning if any asset has >5% missing observations.
    
    Args:
        prices (pd.DataFrame): Asset prices with shape (T, A).
                               Columns are pd.Series[float].
                               
    Returns:
        pd.DataFrame: Log-returns of shape (T-1, A).
    """
    # 1. Forward-fill NaN prices
    filled_prices = prices.ffill()
    
    # 2. Check for missing values (> 5%)
    missing_pct = prices.isna().mean()
    if (missing_pct > 0.05).any():
        bad_assets = missing_pct[missing_pct > 0.05].index.tolist()
        warnings.warn(
            f"Assets {bad_assets} have >5% missing values.",
            RuntimeWarning
        )
        
    # 3. Vectorized log-returns
    # log(P_t) - log(P_{t-1})
    log_returns = np.log(filled_prices).diff().iloc[1:]
    
    return log_returns

class RollingZScoreNormalizer:
    """
    Vectorized rolling Z-Score normalizer with no look-ahead bias.
    
    Attributes:
        window_size (int): Max window for calculating rolling stats.
        means (np.ndarray): Stored rolling means for inverse transform.
        stds (np.ndarray): Stored rolling stds for inverse transform.
    """
    def __init__(self, window_size: int):
        self.window_size = window_size
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        """
        Computes rolling mu and sigma and normalizes x.
        Uses an expanding window clipped at self.window_size.
        
        Args:
            x (np.ndarray): Returns of shape (T, A).
            
        Returns:
            np.ndarray: Normalized returns clipped to [-5, 5].
        """
        T, A = x.shape
        df = pd.DataFrame(x)
        
        # Expanding window clipped at window_size avoids look-ahead bias
        # and uses all available historical data up to window_size.
        rolling = df.rolling(window=self.window_size, min_periods=1)
        
        self.means = rolling.mean().values
        self.stds = rolling.std().values
        
        # Handle division by zero for initial or constant periods
        # Use 1.0 for std if it's 0 or NaN to avoid Inf/NaN
        safe_stds = np.where((self.stds == 0) | np.isnan(self.stds), 1.0, self.stds)
        
        z_normalized = (x - self.means) / safe_stds
        
        # Clip to handle outliers without removal
        return np.clip(z_normalized, -5.0, 5.0)

    def inverse_transform(self, z_normalized: np.ndarray) -> np.ndarray:
        """
        Inverts the normalization using stored rolling stats.
        
        Args:
            z_normalized (np.ndarray): Normalized returns (T, A).
            
        Returns:
            np.ndarray: Original scale returns (T, A).
        """
        if self.means is None or self.stds is None:
            raise ValueError("Normalizer must be fit before inverse_transform.")
            
        safe_stds = np.where((self.stds == 0) | np.isnan(self.stds), 1.0, self.stds)
        return (z_normalized * safe_stds) + self.means

class FinancialWindowDataset(Dataset):
    """
    PyTorch Dataset for multi-asset rolling windows.
    """
    def __init__(self, returns: np.ndarray, window_size: int, stride: int = 1):
        """
        Args:
            returns (np.ndarray): Returns of shape (T_total, A).
            window_size (int): Temporal window length (T).
            stride (int): Step size between windows.
        """
        self.returns = returns.astype(np.float32)
        self.window_size = window_size
        self.stride = stride
        
        # Calculate indices for valid windows
        self.indices = np.arange(0, len(returns) - window_size + 1, stride)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Returns a window of shape (window_size, A).
        """
        start = self.indices[idx]
        end = start + self.window_size
        window = self.returns[start:end]
        return torch.from_numpy(window)

    def __repr__(self) -> str:
        T_total, A = self.returns.shape
        n_samples = len(self)
        coverage_days = n_samples * self.stride + self.window_size - 1
        return (f"FinancialWindowDataset("
                f"samples={n_samples}, "
                f"assets={A}, "
                f"window_size={self.window_size}, "
                f"coverage={coverage_days} trading days)")

def create_dataloaders(
    returns: np.ndarray,
    window_size: int,
    batch_size: int,
    stride: int = 1
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates walk-forward train/val/test split (70/15/15).
    Ensures temporal ordering to prevent leakage.
    
    Args:
        returns (np.ndarray): Returns of shape (T, A).
        window_size (int): Window length.
        batch_size (int): Training batch size.
        stride (int): Stride for windows.
        
    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: (train_loader, val_loader, test_loader).
    """
    T = len(returns)
    
    # Calculate split points
    train_idx = int(T * 0.7)
    val_idx = int(T * 0.85)
    
    train_data = returns[:train_idx]
    val_data = returns[train_idx:val_idx]
    test_data = returns[val_idx:]
    
    # Requirement: Test set must cover >= 252 trading days
    if len(test_data) < 252:
        raise ValueError(f"Test set length {len(test_data)} < 252 trading days.")
        
    train_ds = FinancialWindowDataset(train_data, window_size, stride)
    val_ds = FinancialWindowDataset(val_data, window_size, stride)
    test_ds = FinancialWindowDataset(test_data, window_size, stride)
    
    # Walk-forward: shuffle=False
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

# --- Data Integrity Checklist ---

def run_data_integrity_checklist():
    """Standalone test suite for pipeline validation."""
    print("Running Data Integrity Checklist...")
    
    # 1. Mock Price Data (T=2000, A=10)
    T, A = 2000, 10
    prices = pd.DataFrame(
        np.cumprod(1 + np.random.normal(0, 0.01, (T, A)), axis=0),
        columns=[f"Asset_{i}" for i in range(A)]
    )
    # Inject some NaNs
    prices.iloc[10:15, 0] = np.nan
    
    # 2. Compute Log Returns
    returns_df = compute_log_returns(prices)
    assert returns_df.shape == (T - 1, A), "Inconsistent return shape"
    assert not returns_df.isna().any().any(), "NaNs found in log-returns"
    assert returns_df.values.dtype == np.float64, "Incorrect return dtype"
    
    # 3. Normalization
    returns_np = returns_df.values
    window_size = 60
    normalizer = RollingZScoreNormalizer(window_size)
    z_norm = normalizer.fit_transform(returns_np)
    
    assert z_norm.shape == (T - 1, A), "Normalization changed shape"
    assert np.all(z_norm >= -5.0) and np.all(z_norm <= 5.0), "Clipping failed"
    
    # Inverse check (approximate due to clipping)
    # If we don't clip, it should be exact. For testing, skip extreme values.
    z_no_clip = (returns_np - normalizer.means) / np.where(normalizer.stds == 0, 1, normalizer.stds)
    z_no_clip = np.nan_to_num(z_no_clip)
    inv = normalizer.inverse_transform(z_no_clip)
    # First few rows might be NaN in means/stds if min_periods > 1, but we used 1.
    np.testing.assert_allclose(inv[1:], returns_np[1:], rtol=1e-5, atol=1e-8)
    
    # 4. Dataset
    ds = FinancialWindowDataset(z_norm, window_size=30, stride=5)
    sample = ds[0]
    assert isinstance(sample, torch.Tensor), "Dataset must return torch.Tensor"
    assert sample.shape == (30, A), f"Expected (30, {A}), got {sample.shape}"
    assert sample.dtype == torch.float32, "Return dtype must be float32"
    
    # 5. Dataloaders
    train_l, val_l, test_l = create_dataloaders(z_norm, window_size=30, batch_size=32, stride=1)
    
    # Verify temporal split
    assert len(test_l.dataset.returns) >= 252, "Test set too small"
    
    first_batch = next(iter(train_l))
    assert first_batch.shape == (32, 30, A), "DataLoader batch shape mismatch"
    
    print("All integrity checks passed!")

if __name__ == "__main__":
    run_data_integrity_checklist()
