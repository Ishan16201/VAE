# Financial Variational Autoencoder (VAE) Infrastructure

A production-grade, multi-asset generative framework for financial time-series analysis, risk management, and alpha generation.

## 🚀 Overview

This repository implements a hierarchical Variational Autoencoder designed specifically for the complexities of financial returns (non-stationarity, leptokurtosis, and dynamic cross-asset correlations). The system extracts learned "latent factors" that capture the underlying state of the market, enabling sophisticated regime detection, anomaly scoring, and tail-risk stress testing.

## ✨ Key Features

### 🏛️ Architecture
- **Hierarchical Encoder**: Combines per-asset LSTM temporal encoding with cross-asset Multi-Head Attention to learn dynamic correlations.
- **TCN Decoder**: Reconstructs multi-asset windows using a Temporal Convolutional Network for local smoothness and an MLP for global latent projection.
- **Student-t Likelihood**: Integrated reconstruction loss with learnable degrees of freedom ($\nu$) to handle fat-tailed (leptokurtic) financial returns.

### 🛡️ Training Stability (Anti-Posterior Collapse)
- **KL Annealing**: Supports Linear and Cyclical $\beta$ schedules to ensure the latent space becomes informative before regularization dominates.
- **Free Bits Regularization**: Prevents individual latent dimensions from collapsing to the prior, maintaining factor persistence.
- **Mixed Precision (AMP)**: Defensive training loop with `torch.amp` and gradient clipping for stability in LSTM-based architectures.

### 📊 Quantitative Intelligence
- **Regime Detection**: Gaussian Mixture Models (GMM) applied to latent trajectories for unsupervised market state identification.
- **Anomaly Scoring**: Dual-signal scoring using ELBO (Likelihood-based) and Mahalanobis distance in latent space.
- **Stress Testing**: Importance-weighted sampling from the latent prior ($|z| > 2\sigma$) to generate synthetic extreme market scenarios.
- **Latent VaR**: Monte Carlo Value-at-Risk calibration comparing generative performance against empirical history.

### 🏆 Backtesting & Reporting
- **Walk-Forward Validation**: Multi-fold expanding window retraining protocol with strict temporal isolation.
- **Data Leakage Auditor**: Hashed-window verification tool to prevent look-ahead bias.
- **PDF Reporting**: Automated generation of high-DPI performance reports including PnL, Drawdowns, Rolling Sharpe, and Regime-colored factor trajectories.

## 📂 Project Structure

```text
├── model.py            # Hierarchical VAE Architecture
├── loss.py             # Robust ELBO Loss (Student-t, KL Annealing)
├── trainer.py          # Production Training Loop & Mixed Precision
├── data_pipeline.py    # Preprocessing, Returns, & Rolling Normalization
├── analysis.py         # Latent Space Intelligence (Regimes, Anomalies)
├── backtest_engine.py  # Walk-Forward Backtester & Factor Signals
├── report_generator.py # PDF Performance Reporting
└── tests/              # Comprehensive Unit & Integration Suites
```

## 🛠️ Installation

```bash
pip install torch numpy pandas matplotlib scikit-learn tqdm
```

## 📈 Usage

### 1. Training the Model
```python
from trainer import VAETrainer
from model import FinancialVAE, FinancialVAEConfig

trainer = VAETrainer(model, config, loss_fn, train_loader, val_loader, device)
trainer.fit(n_epochs=50)
```

### 2. Analysis & Factor Extraction
```python
from analysis import LatentSpaceAnalyzer
analyzer = LatentSpaceAnalyzer(model, device, normalizer)
mu_traj, _ = analyzer.encode_history(returns)
regimes = analyzer.detect_regimes(mu_traj)
```

### 3. Backtesting Alpha Signals
```python
from backtest_engine import VAEBacktestEngine
engine = VAEBacktestEngine(df_returns, config, device)
fold_results = engine.run_walk_forward(n_folds=5)
```

## 📄 Documentation

Theoretical derivations and architectural specifications are available in the `brain/` directory:
- `vae_specification.md`: Mathematical foundations.
- `likelihood_theory.md`: Student-t vs. Gaussian reconstruction.
- `loss_theory.md`: Posterior collapse mechanics.

---
*Developed for Professional Quant Environments.*
