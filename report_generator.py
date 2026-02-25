import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from matplotlib.backends.backend_pdf import PdfPages
import datetime

class VAEBacktestReporter:
    """
    Generates high-DPI PDF reports for VAE backtest performance.
    """
    def __init__(self, backtest_results: Dict[str, Any], output_path: str = None):
        self.results = backtest_results
        self.output_path = output_path or f"VAE_Backtest_Report_{datetime.datetime.now().strftime('%Y%m%d')}.pdf"

    def generate_report(self):
        """
        Produces a multi-panel figure saved to PDF.
        """
        # Set styling
        plt.style.use('seaborn-v0_8-pastel') # Modern look
        fig = plt.figure(figsize=(15, 20))
        
        # 1. Cumulative PnL
        ax1 = plt.subplot(5, 1, 1)
        pnl = self.results['pnl']
        benchmark = self.results['benchmark']
        ax1.plot(pnl, label='VAE Signal Strategy', linewidth=2)
        ax1.plot(benchmark, label='Equal Weight Benchmark', linestyle='--', alpha=0.7)
        ax1.set_title("Cumulative PnL Performance", fontsize=14, fontweight='bold')
        ax1.set_ylabel("Cumulative Return")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Drawdown Chart
        ax2 = plt.subplot(5, 1, 2)
        dd = self.results['drawdown']
        ax2.fill_between(dd.index, dd, 0, color='red', alpha=0.3)
        ax2.set_title("Portfolio Drawdown History", fontsize=14, fontweight='bold')
        ax2.set_ylabel("Drawdown (%)")
        ax2.grid(True, alpha=0.3)

        # 3. Rolling Sharpe (252-day)
        ax3 = plt.subplot(5, 1, 3)
        rolling_sharpe = self.results['rolling_sharpe']
        ax3.plot(rolling_sharpe, color='darkblue')
        ax3.set_title("Rolling 252-Day Sharpe Ratio", fontsize=14, fontweight='bold')
        ax3.axhline(0, color='black', linewidth=0.8)
        ax3.grid(True, alpha=0.3)

        # 4. Latent Factor Trajectory with Regime Coloring
        ax4 = plt.subplot(5, 1, 4)
        mu_traj = self.results['mu_trajectory']
        regimes = self.results['regimes']
        # Plot first 3 components
        for i in range(min(3, mu_traj.shape[1])):
            ax4.plot(mu_traj[:, i], alpha=0.5, label=f'Factor {i+1}')
        
        # Color the background by regime
        unique_regimes = np.unique(regimes)
        colors = plt.cm.get_cmap('Set3', len(unique_regimes))
        for i in range(len(regimes)-1):
            ax4.axvspan(i, i+1, color=colors(regimes[i]), alpha=0.1)
        
        ax4.set_title("Latent Factor Trajectories & Market Regimes", fontsize=14, fontweight='bold')
        ax4.legend()
        
        # 5. Anomaly Scores with Annotations
        ax5 = plt.subplot(5, 1, 5)
        scores = self.results['anomaly_scores']
        ax5.plot(scores, color='purple', linewidth=1.5)
        ax5.set_title("VAE Anomaly Scores (ELBO)", fontsize=14, fontweight='bold')
        
        # Annotate peaks
        peaks = scores[scores > scores.quantile(0.99)]
        for idx in peaks.index:
            ax5.annotate('Peak', xy=(idx, peaks[idx]), xytext=(idx, peaks[idx]*1.1),
                         arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=4))

        plt.tight_layout(pad=3.0)
        
        # Save to High-DPI PDF
        with PdfPages(self.output_path) as pdf:
            pdf.savefig(fig, dpi=300)
            
        print(f"Final Backtest Report saved to: {self.output_path}")
        self.print_summary_table()

    def print_summary_table(self):
        metrics = self.results['metrics']
        print("\n" + "="*40)
        print("VAE BACKTEST PERFORMANCE SUMMARY")
        print("="*40)
        for k, v in metrics.items():
            print(f"{k:<20}: {v:>10.4f}")
        print("="*40)
