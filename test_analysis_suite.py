import torch
import numpy as np
import pandas as pd
from model import FinancialVAE, FinancialVAEConfig
from analysis import LatentSpaceAnalyzer
import os

class MockNormalizer:
    def inverse_transform(self, x):
        return x # Identity for testing

def test_analysis_suite():
    print("Starting Analysis Suite verification...")
    
    # 1. Setup Mock Model & Data
    B, T, A = 16, 10, 5
    latent_dim = 4
    config = FinancialVAEConfig(
        n_assets=A,
        window_size=T,
        latent_dim=latent_dim,
        hidden_dim=32,
        n_heads=2
    )
    device = torch.device("cpu")
    model = FinancialVAE(config)
    normalizer = MockNormalizer()
    
    analyzer = LatentSpaceAnalyzer(model, device, normalizer)
    
    # 2. Test History Encoding
    # Input windows (N, T, A)
    n_windows = 50
    mock_returns = torch.randn(n_windows, T, A)
    mu_traj, log_var_traj = analyzer.encode_history(mock_returns)
    assert mu_traj.shape == (n_windows, latent_dim)
    assert log_var_traj.shape == (n_windows, latent_dim)
    print("- encode_history passed")
    
    # 3. Test Regime Detection (GMM)
    # Mocking a trajectory with two clusters
    cluster1 = torch.randn(25, latent_dim) + 5
    cluster2 = torch.randn(25, latent_dim) - 5
    mu_traj_clusters = torch.cat([cluster1, cluster2], dim=0)
    
    # Use a mock showing function to avoid blocking on plot.show()
    import matplotlib.pyplot as plt
    plt.show = lambda: None 
    
    labels = analyzer.detect_regimes(mu_traj_clusters, n_regimes=2)
    assert len(labels) == 50
    assert len(np.unique(labels)) == 2
    print("- detect_regimes passed")
    
    # 4. Test Anomaly Scores
    # Create one anomalous window (large values)
    anomaly_window = torch.randn(1, T, A) * 10.0
    normal_window = torch.randn(1, T, A) * 0.1
    windows = torch.cat([normal_window, anomaly_window], dim=0)
    
    scores = analyzer.compute_reconstruction_anomaly_score(windows)
    assert scores.shape == (2, 2)
    # ELBO score (index 0) should be higher for anomaly
    assert scores[1, 0] > scores[0, 0]
    print("- anomaly_score passed")
    
    # 5. Test Stress Generation
    n_scenarios = 10
    scenarios_df = analyzer.generate_stress_scenarios(n_scenarios)
    assert isinstance(scenarios_df, pd.DataFrame)
    assert len(scenarios_df) == n_scenarios * T
    assert 'Scenario_ID' in scenarios_df.columns
    print("- generate_stress_scenarios passed")
    
    # 6. Test Latent VaR
    weights = torch.ones(A) / A
    empirical_returns = np.random.randn(100) * 0.02
    var_results = analyzer.compute_latent_var(weights, empirical_returns, n_samples=100)
    assert 'var_99' in var_results
    assert 'calibration_ratio' in var_results
    print("- compute_latent_var passed")
    
    print("\nAll LatentSpaceAnalyzer tests passed!")

if __name__ == "__main__":
    test_analysis_suite()
