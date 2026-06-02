import pandas as pd
import numpy as np
import logging
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from src import config

logger = logging.getLogger(__name__)

# Try to import CTGAN, else we use our custom fallback PyTorch GAN
CTGAN_AVAILABLE = False
try:
    from ctgan import CTGAN
    CTGAN_AVAILABLE = True
    logger.info("CTGAN library detected and available for synthetic data generation.")
except ImportError:
    logger.warning("CTGAN library not found. Using custom fallback PyTorch Tabular GAN.")

class TabularGenerator(nn.Module):
    """Fallback PyTorch Generator for tabular data."""
    def __init__(self, latent_dim, output_dim):
        super(TabularGenerator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Linear(512, output_dim),
            nn.Tanh() # assumes inputs scaled close to [-1, 1]
        )
        
    def forward(self, z):
        return self.model(z)

class TabularDiscriminator(nn.Module):
    """Fallback PyTorch Discriminator for tabular data."""
    def __init__(self, input_dim):
        super(TabularDiscriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        return self.model(x)

class FraudGANGenerator:
    """Generates synthetic fraud data to solve class imbalance using GANs."""
    
    def __init__(self):
        self.epochs = config.GAN_EPOCHS
        self.batch_size = config.GAN_BATCH_SIZE
        
    def generate_synthetic_fraud(self, X_train: pd.DataFrame, y_train: np.ndarray) -> tuple:
        """Train GAN on minority (fraud) records and generate balanced dataset.
        
        Args:
            X_train: Training features DataFrame
            y_train: Training labels array
            
        Returns:
            X_train_balanced, y_train_balanced
        """
        logger.info("Starting synthetic fraud data generation sequence...")
        
        # 1. Filter minority class (is_fraud == 1)
        fraud_mask = (y_train == 1)
        X_fraud = X_train[fraud_mask].copy()
        
        n_fraud = len(X_fraud)
        n_majority = len(y_train) - n_fraud
        
        if n_fraud < 10:
            logger.warning("Very few fraud cases (%d). Skipping GAN balancing.", n_fraud)
            return X_train, y_train
            
        target_count = int(n_fraud * config.GAN_SAMPLE_MULTIPLIER)
        # Cap synthetic generation so we don't exceed majority class count excessively
        target_count = min(target_count, n_majority - n_fraud)
        
        if target_count <= 0:
            logger.info("Dataset is already balanced. Skipping GAN generation.")
            return X_train, y_train
            
        logger.info("Original Fraud count: %d. Majority class count: %d. Target synthetic to generate: %d", 
                    n_fraud, n_majority, target_count)
        
        # Determine categorical columns present in training data
        cat_cols = [col for col in config.CATEGORICAL_COLUMNS if col in X_train.columns]
        
        synthetic_df = None
        
        if CTGAN_AVAILABLE:
            try:
                # Initialize CTGAN model
                ctgan_model = CTGAN(epochs=self.epochs, batch_size=self.batch_size, verbose=False)
                logger.info("Training CTGAN model for %d epochs...", self.epochs)
                ctgan_model.fit(X_fraud, discrete_columns=cat_cols)
                
                logger.info("Generating %d synthetic fraud records using CTGAN...", target_count)
                synthetic_df = ctgan_model.sample(target_count)
            except Exception as e:
                logger.error("CTGAN training encountered an error: %s. Falling back to PyTorch GAN.", str(e))
                synthetic_df = self._run_pytorch_fallback_gan(X_fraud, target_count, cat_cols)
        else:
            synthetic_df = self._run_pytorch_fallback_gan(X_fraud, target_count, cat_cols)
            
        # Add labels to synthetic data (all generated records are fraud)
        synthetic_df[config.TARGET_COLUMN] = 1
        
        # Save synthetic data to CSV
        synth_csv_path = config.SYNTHETIC_DATA_DIR / "synthetic_fraud.csv"
        synthetic_df.to_csv(synth_csv_path, index=False)
        logger.info("Saved synthetic fraud dataset to %s", synth_csv_path)
        
        # 3. Create Balanced Dataset (original data + synthetic fraud)
        X_synth = synthetic_df.drop(columns=[config.TARGET_COLUMN])
        y_synth = synthetic_df[config.TARGET_COLUMN].values
        
        X_train_balanced = pd.concat([X_train, X_synth], axis=0).reset_index(drop=True)
        y_train_balanced = np.concatenate([y_train, y_synth], axis=0)
        
        logger.info("Balanced dataset constructed. New shape X: %s, Fraud ratio: %.2f%%", 
                    X_train_balanced.shape, (np.sum(y_train_balanced == 1) / len(y_train_balanced)) * 100)
        
        # 4. Generate comparison plots
        self._plot_comparisons(X_fraud, X_synth)
        
        return X_train_balanced, y_train_balanced
        
    def _run_pytorch_fallback_gan(self, X_fraud: pd.DataFrame, num_samples: int, cat_cols: list) -> pd.DataFrame:
        """Fallback lightweight PyTorch Tabular GAN."""
        logger.info("Running lightweight PyTorch Tabular GAN...")
        
        # Split numeric and categorical
        num_cols = [c for c in X_fraud.columns if c not in cat_cols]
        
        # Prepare numeric tensor (scaled)
        X_num = X_fraud[num_cols].values
        X_num_tensor = torch.FloatTensor(X_num)
        
        # Train basic GAN on numeric features
        latent_dim = 16
        output_dim = X_num.shape[1]
        
        generator = TabularGenerator(latent_dim, output_dim)
        discriminator = TabularDiscriminator(output_dim)
        
        g_optimizer = optim.Adam(generator.parameters(), lr=0.001, betas=(0.5, 0.999))
        d_optimizer = optim.Adam(discriminator.parameters(), lr=0.001, betas=(0.5, 0.999))
        criterion = nn.BCELoss()
        
        # PyTorch Train Loop (brief for speed)
        n_epochs = self.epochs * 2
        batch_size = min(32, len(X_fraud))
        dataset = torch.utils.data.TensorDataset(X_num_tensor)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        generator.train()
        discriminator.train()
        
        for epoch in range(n_epochs):
            for i, (real_x,) in enumerate(dataloader):
                curr_batch_size = real_x.size(0)
                
                # Labels
                real_labels = torch.ones(curr_batch_size, 1)
                fake_labels = torch.zeros(curr_batch_size, 1)
                
                # --- Train Discriminator ---
                d_optimizer.zero_grad()
                
                # Real loss
                d_real = discriminator(real_x)
                d_real_loss = criterion(d_real, real_labels)
                
                # Fake loss
                z = torch.randn(curr_batch_size, latent_dim)
                fake_x = generator(z)
                d_fake = discriminator(fake_x.detach())
                d_fake_loss = criterion(d_fake, fake_labels)
                
                d_loss = d_real_loss + d_fake_loss
                d_loss.backward()
                d_optimizer.step()
                
                # --- Train Generator ---
                g_optimizer.zero_grad()
                d_fake_g = discriminator(fake_x)
                g_loss = criterion(d_fake_g, real_labels)
                g_loss.backward()
                g_optimizer.step()
                
        # Generate samples
        generator.eval()
        with torch.no_grad():
            z = torch.randn(num_samples, latent_dim)
            generated_num = generator(z).numpy()
            
        # Reconstruct DataFrame
        generated_df = pd.DataFrame(generated_num, columns=num_cols)
        
        # Categorical columns: sample from real distributions
        for col in cat_cols:
            real_probs = X_fraud[col].value_counts(normalize=True)
            sampled_cats = np.random.choice(real_probs.index, size=num_samples, p=real_probs.values)
            generated_df[col] = sampled_cats
            
        # Maintain correct column ordering
        generated_df = generated_df[X_fraud.columns]
        
        logger.info("Fallback PyTorch Tabular GAN successfully generated samples.")
        return generated_df
        
    def _plot_comparisons(self, original_fraud: pd.DataFrame, synthetic_fraud: pd.DataFrame):
        """Create and save visualization plots comparing original and synthetic data distribution."""
        fig_path = config.REPORTS_DIR / "gan_distribution_comparison.png"
        
        # Find numeric columns
        num_cols = [c for c in original_fraud.columns if c not in config.CATEGORICAL_COLUMNS][:2]
        
        if not num_cols:
            return
            
        fig, axes = plt.subplots(1, len(num_cols), figsize=(12, 5))
        if len(num_cols) == 1:
            axes = [axes]
            
        for i, col in enumerate(num_cols):
            axes[i].hist(original_fraud[col], bins=20, alpha=0.6, label="Original Fraud", color="blue", density=True)
            axes[i].hist(synthetic_fraud[col], bins=20, alpha=0.6, label="Synthetic Fraud", color="orange", density=True)
            axes[i].set_title(f"Distribution Comparison: {col}")
            axes[i].set_xlabel(col)
            axes[i].set_ylabel("Density")
            axes[i].legend()
            
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150)
        plt.close()
        logger.info("Saved synthetic comparison plot to %s", fig_path)
