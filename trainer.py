import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Tuple, Dict, List, Optional, Any
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

from model import FinancialVAE, FinancialVAEConfig
from loss import ELBOLoss

class VAETrainer:
    """
    Production-grade Trainer for Financial VAE.
    Handles scheduling, mixed-precision, and extensive diagnostics.
    """
    def __init__(
        self,
        model: FinancialVAE,
        config: FinancialVAEConfig,
        loss_fn: ELBOLoss,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        checkpoint_dir: str = "checkpoints",
        lr: float = 1e-3,
        weight_decay: float = 1e-5
    ):
        self.model = model.to(device)
        self.config = config
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)

        self.optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=lr, 
            weight_decay=weight_decay
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, 
            T_0=10, 
            T_mult=2, 
            eta_min=1e-6
        )
        
        self.scaler = GradScaler()
        
        # Diagnostics history
        self.history = {
            'train_elbo': [],
            'val_elbo': [],
            'kl_history': [],    # List of np.array (per-dim KL)
            'grad_norms': [],
            'active_dims': []
        }
        
        self.global_step = 0
        self.best_val_loss = float('inf')

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        epoch_metrics = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            if isinstance(batch, (list, tuple)):
                x = batch[0].to(self.device)
            else:
                x = batch.to(self.device)
            
            # Anti-pattern Guard: Never call loss.item() before backward
            self.optimizer.zero_grad(set_to_none=True) # Efficiency booster
            
            with autocast():
                x_hat, mu, log_var = self.model(x)
                loss, diagnostics = self.loss_fn(
                    x, x_hat, mu, log_var, 
                    step=self.global_step,
                    likelihood_mode='student_t', # Preferred in specification
                    nu_raw=self.model.nu_raw
                )
            
            self.scaler.scale(loss).backward()
            
            # Gradient Clipping
            # Gradient explosion is common in LSTMs due to temporal unrolling (vanishing/exploding gradients).
            # Max_norm=1.0 is a safe production choice to stabilize the latent parameter projection.
            self.scaler.unscale_(self.optimizer)
            grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Monitoring mu projection gradient norm (Indicator of Posterior Collapse)
            mu_grad_norm = torch.norm(self.model.encoder.fc_mu.weight.grad).item()
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Progress update
            epoch_metrics.append(diagnostics['loss'])
            self.history['grad_norms'].append(grad_norm.item())
            self.global_step += 1
            
            pbar.set_postfix({
                'ELBO': f"{diagnostics['loss']:.2f}",
                'KL': f"{diagnostics['kl_total']:.2f}",
                'Active': diagnostics['n_active_dims']
            })

        # Anti-pattern Guard: Scheduler step after optimizer step
        self.scheduler.step(epoch)
        return {'train_loss': np.mean(epoch_metrics)}

    def validate(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        val_losses = []
        all_x, all_x_hat = [], []
        kl_accum = None
        
        with torch.no_grad():
            for batch in self.val_loader:
                if isinstance(batch, (list, tuple)):
                    x = batch[0].to(self.device)
                else:
                    x = batch.to(self.device)
                x_hat, mu, log_var = self.model(x)
                loss, diag = self.loss_fn(
                    x, x_hat, mu, log_var, 
                    step=self.global_step,
                    likelihood_mode='student_t',
                    nu_raw=self.model.nu_raw
                )
                val_losses.append(loss.item())
                
                # For R-Squared
                all_x.append(x.cpu().numpy())
                all_x_hat.append(x_hat.cpu().numpy())
                
                # For KL heatmap
                kl_batch = np.array(diag['kl_per_dim'])
                if kl_accum is None:
                    kl_accum = kl_batch
                else:
                    kl_accum += kl_batch

        avg_kl = kl_accum / len(self.val_loader)
        self.history['kl_history'].append(avg_kl)
        self.history['active_dims'].append(np.sum(avg_kl > 0.1))
        
        # Compute R-Squared per asset
        x_val = np.concatenate(all_x, axis=0)
        x_hat_val = np.concatenate(all_x_hat, axis=0)
        
        # (N, T, A) -> reshape to calculate per-asset R2
        r2_per_asset = []
        for a in range(self.config.n_assets):
            y_true = x_val[:, :, a].flatten()
            y_pred = x_hat_val[:, :, a].flatten()
            ss_res = np.sum((y_true - y_pred)**2)
            ss_tot = np.sum((y_true - np.mean(y_true))**2)
            r2 = 1 - (ss_res / (ss_tot + 1e-8))
            r2_per_asset.append(r2)
            
        avg_val_loss = np.mean(val_losses)
        return {
            'val_loss': avg_val_loss,
            'avg_r2': np.mean(r2_per_asset),
            'min_r2': np.min(r2_per_asset)
        }

    def fit(self, n_epochs: int, patience: int = 10):
        print("Starting training...")
        no_improve = 0
        
        for epoch in range(n_epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate(epoch)
            
            self.history['train_elbo'].append(train_metrics['train_loss'])
            self.history['val_elbo'].append(val_metrics['val_loss'])
            
            print(f"Epoch {epoch}: Val ELBO={val_metrics['val_loss']:.4f}, Mean R2={val_metrics['avg_r2']:.4f}, Active Dims={self.history['active_dims'][-1]}")
            
            if val_metrics['val_loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['val_loss']
                no_improve = 0
                self.save_checkpoint("best_model.pth")
            else:
                no_improve += 1
                
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
        
        self.plot_training_diagnostics()

    def save_checkpoint(self, filename: str):
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'best_val_loss': self.best_val_loss,
            'history': self.history
        }, path)
        print(f"Checkpoint saved to {path}")

    def plot_training_diagnostics(self):
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. ELBO History
        axes[0, 0].plot(self.history['train_elbo'], label='Train')
        axes[0, 0].plot(self.history['val_elbo'], label='Val')
        axes[0, 0].set_title("ELBO History")
        axes[0, 0].legend()
        
        # 2. KL Heatmap
        kl_matrix = np.stack(self.history['kl_history']) # (Epochs, LatentDim)
        im = axes[0, 1].imshow(kl_matrix.T, aspect='auto', interpolation='nearest', cmap='viridis')
        axes[0, 1].set_title("KL per Latent Dimension Heatmap")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Latent Dimension")
        fig.colorbar(im, ax=axes[0, 1])
        
        # 3. Grad Norms
        axes[1, 0].plot(self.history['grad_norms'])
        axes[1, 0].set_title("Gradient Norms (Batch Steps)")
        axes[1, 0].set_yscale('log')
        
        # 4. Active Dimensions
        axes[1, 1].plot(self.history['active_dims'])
        axes[1, 1].set_title("Active Latent Dimensions (KL > 0.1)")
        axes[1, 1].set_xlabel("Epoch")
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.checkpoint_dir, "training_diagnostics.png"))
        print(f"Diagnostic plot saved to {os.path.join(self.checkpoint_dir, 'training_diagnostics.png')}")
        plt.show()
