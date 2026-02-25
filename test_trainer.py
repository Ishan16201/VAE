import torch
from torch.utils.data import DataLoader, TensorDataset
from model import FinancialVAE, FinancialVAEConfig
from loss import ELBOLoss
from trainer import VAETrainer
import os
import shutil

def test_trainer_mock_run():
    """
    Verifies the VAETrainer with a mock training cycle.
    1. Instantiates VAE and Trainer.
    2. Runs 2 epochs of training/validation.
    3. Verifies checkpoint creation.
    4. Verifies diagnostic plot generation.
    """
    print("Starting mock training run...")
    
    # Hyperparameters
    B, T, A = 16, 60, 20
    latent_dim = 8
    hidden_dim = 64
    n_heads = 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    config = FinancialVAEConfig(
        n_assets=A,
        window_size=T,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        n_heads=n_heads
    )
    
    # 1. Initialize Components
    model = FinancialVAE(config)
    loss_fn = ELBOLoss(warmup_steps=5, free_bits=0.1, schedule='linear_warmup')
    
    # Mock Data: (Samples, T, A)
    n_samples = 100
    x_train = torch.randn(n_samples, T, A)
    x_val = torch.randn(20, T, A)
    
    train_loader = DataLoader(TensorDataset(x_train), batch_size=16)
    val_loader = DataLoader(TensorDataset(x_val), batch_size=10)
    
    checkpoint_dir = "test_checkpoints"
    if os.path.exists(checkpoint_dir):
        shutil.rmtree(checkpoint_dir)
        
    trainer = VAETrainer(
        model=model,
        config=config,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=checkpoint_dir,
        lr=1e-3
    )
    
    # 2. Run Mock Fit (2 epochs)
    trainer.fit(n_epochs=2)
    
    # 3. Verify Checkpoints
    assert os.path.exists(os.path.join(checkpoint_dir, "best_model.pth")), "Best model checkpoint missing"
    
    # 4. Verify Diagnostic Plot
    assert os.path.exists(os.path.join(checkpoint_dir, "training_diagnostics.png")), "Diagnostic plot missing"
    
    # 5. Check Monotonicity of Active Dims (Simple check for 2 steps)
    # Since we only do 2 epochs, we just check they exist
    assert len(trainer.history['active_dims']) == 2
    
    print("\ntest_trainer_mock_run passed successfully!")

if __name__ == "__main__":
    test_trainer_mock_run()
