"""
Deep Learning Multi-Horizon Trend & Return Predictor.
PyTorch LSTM with Temporal Attention mechanism for directional probability
and magnitude forecasting over 1d, 5d, and 21d horizons.
"""

from typing import Dict, Any, Tuple, Optional
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


class TemporalAttention(nn.Module):
    """Attention over lookback time steps."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        # lstm_out shape: [batch, seq_len, hidden_dim]
        weights = torch.softmax(self.attn(lstm_out), dim=1)  # [batch, seq_len, 1]
        context = torch.sum(weights * lstm_out, dim=1)        # [batch, hidden_dim]
        return context


class MultiHorizonLSTMAttention(nn.Module):
    """
    Multi-task Neural Architecture:
    - Shared Bidirectional LSTM + Temporal Attention encoder
    - Dual heads per horizon (1d, 5d, 21d):
        Head A: Directional Probability (Logits -> Sigmoid)
        Head B: Expected Return Magnitude (Continuous regression)
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True
        )
        self.attention = TemporalAttention(hidden_dim * 2)

        # 1-day horizon heads
        self.head_dir_1d = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        self.head_ret_1d = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

        # 5-day horizon heads
        self.head_dir_5d = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        self.head_ret_5d = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        lstm_out, _ = self.lstm(x)
        context = self.attention(lstm_out)

        return {
            "dir_1d_logit": self.head_dir_1d(context).squeeze(-1),
            "ret_1d": self.head_ret_1d(context).squeeze(-1),
            "dir_5d_logit": self.head_dir_5d(context).squeeze(-1),
            "ret_5d": self.head_ret_5d(context).squeeze(-1),
        }


class TrendPredictor:
    """
    High-level training and inference wrapper for the trend prediction model.
    """

    def __init__(self, input_dim: int, seq_len: int = 21, device: Optional[str] = None):
        self.seq_len = seq_len
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MultiHorizonLSTMAttention(input_dim=input_dim).to(self.device)

    def _create_sequences(
        self, X: np.ndarray, y_dict: Optional[Dict[str, np.ndarray]] = None
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        """Creates sliding window sequence batches [N - seq_len, seq_len, features]."""
        n_samples = len(X)
        if n_samples < self.seq_len:
            raise ValueError(f"Need at least {self.seq_len} samples, got {n_samples}")

        seq_X = []
        for i in range(n_samples - self.seq_len + 1):
            seq_X.append(X[i : i + self.seq_len])
        seq_X = np.array(seq_X, dtype=np.float32)

        if y_dict is None:
            return seq_X, None

        aligned_y = {}
        for k, v in y_dict.items():
            aligned_y[k] = np.array(v[self.seq_len - 1 :], dtype=np.float32)

        return seq_X, aligned_y

    def train_model(
        self,
        X_train: np.ndarray,
        y_train_df: pd.DataFrame,
        epochs: int = 15,
        batch_size: int = 64,
        lr: float = 0.001,
    ) -> Dict[str, list]:
        """
        Trains multi-task LSTM model using joint BCE + MSE loss.
        """
        self.model.train()
        y_dict = {
            "dir_1d": y_train_df["target_dir_1d"].values,
            "ret_1d": y_train_df["target_ret_1d"].values,
            "dir_5d": y_train_df["target_dir_5d"].values,
            "ret_5d": y_train_df["target_ret_5d"].values,
        }

        seq_X, seq_y = self._create_sequences(X_train, y_dict)

        tensor_x = torch.tensor(seq_X, dtype=torch.float32)
        tensor_dir_1d = torch.tensor(seq_y["dir_1d"], dtype=torch.float32)
        tensor_ret_1d = torch.tensor(seq_y["ret_1d"], dtype=torch.float32)
        tensor_dir_5d = torch.tensor(seq_y["dir_5d"], dtype=torch.float32)
        tensor_ret_5d = torch.tensor(seq_y["ret_5d"], dtype=torch.float32)

        dataset = TensorDataset(tensor_x, tensor_dir_1d, tensor_ret_1d, tensor_dir_5d, tensor_ret_5d)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        bce_loss = nn.BCEWithLogitsLoss()
        mse_loss = nn.HuberLoss()

        history = {"loss": []}

        for epoch in range(epochs):
            total_loss = 0.0
            for bx, b_d1, b_r1, b_d5, b_r5 in loader:
                bx = bx.to(self.device)
                b_d1, b_r1 = b_d1.to(self.device), b_r1.to(self.device)
                b_d5, b_r5 = b_d5.to(self.device), b_r5.to(self.device)

                optimizer.zero_grad()
                out = self.model(bx)

                l_d1 = bce_loss(out["dir_1d_logit"], b_d1)
                l_r1 = mse_loss(out["ret_1d"], b_r1)
                l_d5 = bce_loss(out["dir_5d_logit"], b_d5)
                l_r5 = mse_loss(out["ret_5d"], b_r5)

                # Balanced composite loss
                loss = l_d1 + (0.1 * l_r1) + l_d5 + (0.05 * l_r5)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(loader)
            history["loss"].append(avg_loss)

        return history

    def predict_latest(self, recent_X: np.ndarray) -> Dict[str, Any]:
        """
        Generates calibrated forecast probabilities for the next period.
        recent_X must have at least seq_len rows.
        """
        self.model.eval()
        if len(recent_X) < self.seq_len:
            raise ValueError(f"Need {self.seq_len} rows of recent data, got {len(recent_X)}")

        window = recent_X[-self.seq_len :]
        input_tensor = torch.tensor(window[np.newaxis, ...], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            out = self.model(input_tensor)
            prob_1d = float(torch.sigmoid(out["dir_1d_logit"]).cpu().numpy()[0])
            ret_1d = float(out["ret_1d"].cpu().numpy()[0])
            prob_5d = float(torch.sigmoid(out["dir_5d_logit"]).cpu().numpy()[0])
            ret_5d = float(out["ret_5d"].cpu().numpy()[0])

        return {
            "horizon_1d": {
                "prob_up": prob_1d,
                "direction": "BULLISH" if prob_1d >= 0.52 else ("BEARISH" if prob_1d <= 0.48 else "NEUTRAL"),
                "expected_return_pct": ret_1d,
                "confidence_score": abs(prob_1d - 0.5) * 2.0,  # Scale to [0, 1]
            },
            "horizon_5d": {
                "prob_up": prob_5d,
                "direction": "BULLISH" if prob_5d >= 0.52 else ("BEARISH" if prob_5d <= 0.48 else "NEUTRAL"),
                "expected_return_pct": ret_5d,
                "confidence_score": abs(prob_5d - 0.5) * 2.0,
            },
        }

    def save(self, filepath: str) -> None:
        torch.save(self.model.state_dict(), filepath)

    def load(self, filepath: str) -> None:
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        self.model.eval()
