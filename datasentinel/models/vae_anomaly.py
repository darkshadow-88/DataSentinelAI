"""
Variational Autoencoder (VAE) for Anomaly Detection
=====================================================

Learns the latent distribution of "normal" data. At inference time,
records with high reconstruction error are flagged as anomalous.

Architecture:
    Encoder: D → 128 → 64 → 32 (μ, σ)
    Decoder: 32 → 64 → 128 → D

Loss: MSE Reconstruction + β * KL Divergence

Author: Shubham Sunder Kadam
"""

import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class AnomalyResult:
    """Container for anomaly detection results."""
    scores: np.ndarray               # Per-record anomaly scores
    is_anomaly: np.ndarray            # Boolean mask of anomalous records
    threshold: float                   # Applied threshold
    reconstruction_errors: np.ndarray  # Raw reconstruction errors
    latent_representations: np.ndarray # Latent space embeddings
    metadata: Dict


class Encoder(nn.Module):
    """Probabilistic encoder mapping input to latent distribution parameters."""

    def __init__(self, input_dim: int, hidden_dims: List[int], latent_dim: int):
        super().__init__()
        layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.2),
            ])
            prev_dim = h_dim

        self.network = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.network(x)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    """Decoder reconstructing input from latent representation."""

    def __init__(self, latent_dim: int, hidden_dims: List[int], output_dim: int):
        super().__init__()
        layers = []
        prev_dim = latent_dim

        for h_dim in reversed(hidden_dims):
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.2),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.network(z)


class VariationalAutoencoder(nn.Module):
    """Complete VAE model with reparameterization trick."""

    def __init__(self, input_dim: int, hidden_dims: List[int], latent_dim: int):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dims, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dims, input_dim)
        self.latent_dim = latent_dim

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample from latent distribution using reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)
        return x_recon, mu, logvar

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Get latent representation (mean) without sampling."""
        mu, _ = self.encoder(x)
        return mu


class VAEAnomalyDetector:
    """
    Production-grade anomaly detector using a Variational Autoencoder.
    
    The detector learns the distribution of normal data during training.
    At inference, records with high reconstruction error (exceeding an
    adaptive threshold) are flagged as anomalous.
    
    Features:
        - Adaptive thresholding (μ + kσ of training errors)
        - Early stopping with patience
        - Learning rate scheduling
        - Latent space analysis for interpretability
        - Batch inference for large datasets
    
    Example:
        >>> detector = VAEAnomalyDetector(input_dim=20, latent_dim=8)
        >>> detector.fit(X_train)
        >>> result = detector.detect(X_test)
        >>> print(f"Found {result.is_anomaly.sum()} anomalies")
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Optional[List[int]] = None,
        latent_dim: int = 32,
        beta: float = 0.5,
        threshold_sigma: float = 2.5,
        device: str = "auto",
    ):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims or [128, 64]
        self.latent_dim = latent_dim
        self.beta = beta
        self.threshold_sigma = threshold_sigma

        # Device selection
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = VariationalAutoencoder(
            input_dim, self.hidden_dims, latent_dim
        ).to(self.device)

        self.threshold_: Optional[float] = None
        self.train_errors_mean_: Optional[float] = None
        self.train_errors_std_: Optional[float] = None
        self.is_fitted_ = False

        logger.info(
            f"VAEAnomalyDetector initialized: input_dim={input_dim}, "
            f"latent_dim={latent_dim}, device={self.device}"
        )

    def _vae_loss(
        self, x: torch.Tensor, x_recon: torch.Tensor,
        mu: torch.Tensor, logvar: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute VAE loss = Reconstruction + β * KL Divergence."""
        recon_loss = F.mse_loss(x_recon, x, reduction="mean")
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total_loss = recon_loss + self.beta * kl_loss
        return total_loss, recon_loss, kl_loss

    def fit(
        self,
        X: np.ndarray,
        epochs: int = 50,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        patience: int = 10,
        validation_split: float = 0.15,
        verbose: bool = True,
    ) -> Dict:
        """
        Train the VAE on reference (normal) data.
        
        Args:
            X: Training data array of shape (n_samples, n_features)
            epochs: Maximum training epochs
            batch_size: Batch size for training
            learning_rate: Initial learning rate
            patience: Early stopping patience
            validation_split: Fraction of data for validation
            verbose: Print training progress
            
        Returns:
            Training history dictionary with loss curves
        """
        # Input validation
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError(f"Expected 2D input, got {X.ndim}D")
        if X.shape[1] != self.input_dim:
            raise ValueError(
                f"Input dim mismatch: expected {self.input_dim}, got {X.shape[1]}"
            )

        # Train/validation split
        n_val = int(len(X) * validation_split)
        indices = np.random.permutation(len(X))
        val_idx, train_idx = indices[:n_val], indices[n_val:]

        train_data = torch.FloatTensor(X[train_idx]).to(self.device)
        val_data = torch.FloatTensor(X[val_idx]).to(self.device)

        train_loader = DataLoader(
            TensorDataset(train_data), batch_size=batch_size, shuffle=True
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=1e-5
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
        )

        history = {
            "train_loss": [], "val_loss": [],
            "recon_loss": [], "kl_loss": []
        }
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        self.model.train()
        for epoch in range(epochs):
            epoch_losses = {"total": 0, "recon": 0, "kl": 0}
            n_batches = 0

            for (batch,) in train_loader:
                x_recon, mu, logvar = self.model(batch)
                loss, recon_l, kl_l = self._vae_loss(batch, x_recon, mu, logvar)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_losses["total"] += loss.item()
                epoch_losses["recon"] += recon_l.item()
                epoch_losses["kl"] += kl_l.item()
                n_batches += 1

            avg_train = epoch_losses["total"] / n_batches
            avg_recon = epoch_losses["recon"] / n_batches
            avg_kl = epoch_losses["kl"] / n_batches

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_recon, val_mu, val_logvar = self.model(val_data)
                val_loss, _, _ = self._vae_loss(val_data, val_recon, val_mu, val_logvar)
                val_loss_val = val_loss.item()
            self.model.train()

            scheduler.step(val_loss_val)

            history["train_loss"].append(avg_train)
            history["val_loss"].append(val_loss_val)
            history["recon_loss"].append(avg_recon)
            history["kl_loss"].append(avg_kl)

            # Early stopping
            if val_loss_val < best_val_loss:
                best_val_loss = val_loss_val
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if verbose and (epoch + 1) % 5 == 0:
                lr = optimizer.param_groups[0]["lr"]
                logger.info(
                    f"Epoch {epoch+1}/{epochs} | "
                    f"Train: {avg_train:.6f} | Val: {val_loss_val:.6f} | "
                    f"Recon: {avg_recon:.6f} | KL: {avg_kl:.6f} | LR: {lr:.2e}"
                )

            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.to(self.device)

        # Compute adaptive threshold from training reconstruction errors
        self._compute_threshold(X)
        self.is_fitted_ = True

        logger.info(
            f"Training complete. Threshold: {self.threshold_:.6f} "
            f"(μ={self.train_errors_mean_:.6f}, σ={self.train_errors_std_:.6f})"
        )
        return history

    def _compute_threshold(self, X: np.ndarray):
        """Compute anomaly threshold from training data reconstruction errors."""
        errors = self._reconstruction_errors(X)
        self.train_errors_mean_ = float(np.mean(errors))
        self.train_errors_std_ = float(np.std(errors))
        self.threshold_ = (
            self.train_errors_mean_ + self.threshold_sigma * self.train_errors_std_
        )

    @torch.no_grad()
    def _reconstruction_errors(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Compute per-sample reconstruction errors."""
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        errors = []

        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i + batch_size]
            recon, _, _ = self.model(batch)
            batch_errors = F.mse_loss(recon, batch, reduction="none").mean(dim=1)
            errors.append(batch_errors.cpu().numpy())

        return np.concatenate(errors)

    @torch.no_grad()
    def _get_latent(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Extract latent representations."""
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        latents = []

        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i + batch_size]
            z = self.model.encode(batch)
            latents.append(z.cpu().numpy())

        return np.concatenate(latents)

    def detect(
        self,
        X: np.ndarray,
        threshold: Optional[float] = None,
    ) -> AnomalyResult:
        """
        Detect anomalies in new data.
        
        Args:
            X: Data array of shape (n_samples, n_features)
            threshold: Override threshold (uses adaptive if None)
            
        Returns:
            AnomalyResult with scores, flags, and latent representations
        """
        if not self.is_fitted_:
            raise RuntimeError("Model not fitted. Call fit() first.")

        X = np.asarray(X, dtype=np.float32)
        errors = self._reconstruction_errors(X)
        latents = self._get_latent(X)

        t = threshold if threshold is not None else self.threshold_

        # Normalize scores to [0, 1] range using sigmoid-like transform
        centered = errors - self.train_errors_mean_
        scores = 1 / (1 + np.exp(-centered / max(self.train_errors_std_, 1e-8)))
        is_anomaly = errors > t

        return AnomalyResult(
            scores=scores,
            is_anomaly=is_anomaly,
            threshold=t,
            reconstruction_errors=errors,
            latent_representations=latents,
            metadata={
                "n_samples": len(X),
                "n_anomalies": int(is_anomaly.sum()),
                "anomaly_rate": float(is_anomaly.mean()),
                "mean_error": float(errors.mean()),
                "max_error": float(errors.max()),
                "threshold_used": float(t),
            },
        )

    def save(self, path: str):
        """Save model weights and threshold parameters."""
        torch.save({
            "model_state": self.model.state_dict(),
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "latent_dim": self.latent_dim,
            "beta": self.beta,
            "threshold": self.threshold_,
            "train_errors_mean": self.train_errors_mean_,
            "train_errors_std": self.train_errors_std_,
            "threshold_sigma": self.threshold_sigma,
        }, path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str, device: str = "auto") -> "VAEAnomalyDetector":
        """Load a saved model."""
        checkpoint = torch.load(path, map_location="cpu")
        detector = cls(
            input_dim=checkpoint["input_dim"],
            hidden_dims=checkpoint["hidden_dims"],
            latent_dim=checkpoint["latent_dim"],
            beta=checkpoint["beta"],
            threshold_sigma=checkpoint["threshold_sigma"],
            device=device,
        )
        detector.model.load_state_dict(checkpoint["model_state"])
        detector.threshold_ = checkpoint["threshold"]
        detector.train_errors_mean_ = checkpoint["train_errors_mean"]
        detector.train_errors_std_ = checkpoint["train_errors_std"]
        detector.is_fitted_ = True
        return detector
