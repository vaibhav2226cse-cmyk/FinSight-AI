"""
Deep Learning Multi-Horizon Trend & Return Predictor.
PyTorch Bi-LSTM with Temporal Attention mechanism for directional probability
and magnitude forecasting across 1d, 5d, 21d (1M), 42d (2M), and 63d (3M) horizons.
"""

from typing import Dict, Any, Tuple, Optional, Sequence
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

DEFAULT_HORIZONS: Tuple[int, ...] = (1, 5, 21, 42, 63)


class TemporalAttention(nn.Module):
    """Attention over lookback time steps."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.attn(lstm_out), dim=1)
        return torch.sum(weights * lstm_out, dim=1)


def _make_head(in_dim: int, dropout: float = 0.0) -> nn.Sequential:
    layers = [nn.Linear(in_dim, 32), nn.ReLU()]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(32, 1))
    return nn.Sequential(*layers)


class MultiHorizonLSTMAttention(nn.Module):
    """
    Multi-task Neural Architecture:
    - Shared Bidirectional LSTM + Temporal Attention encoder
    - Dual heads per horizon (1d, 5d, 21d [1M], 42d [2M], 63d [3M]):
        Head A: Directional Probability (Logits -> Sigmoid)
        Head B: Expected Return Magnitude (Continuous regression)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        horizons: Sequence[int] = DEFAULT_HORIZONS,
    ):
        super().__init__()
        self.horizons = tuple(int(h) for h in horizons)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.attention = TemporalAttention(hidden_dim * 2)
        self.dir_heads = nn.ModuleDict(
            {str(h): _make_head(hidden_dim * 2, dropout=dropout) for h in self.horizons}
        )
        self.ret_heads = nn.ModuleDict(
            {str(h): _make_head(hidden_dim * 2, dropout=0.0) for h in self.horizons}
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        lstm_out, _ = self.lstm(x)
        context = self.attention(lstm_out)
        outputs: Dict[str, torch.Tensor] = {}
        for h in self.horizons:
            key = str(h)
            outputs[f"dir_{h}d_logit"] = self.dir_heads[key](context).squeeze(-1)
            outputs[f"ret_{h}d"] = self.ret_heads[key](context).squeeze(-1)
        return outputs


class TrendPredictor:
    """High-level training and inference wrapper for the multi-horizon trend model."""

    _RET_LOSS_WEIGHTS = {1: 0.10, 5: 0.05, 21: 0.025, 42: 0.015, 63: 0.01}

    def __init__(
        self,
        input_dim: int,
        seq_len: int = 21,
        device: Optional[str] = None,
        horizons: Sequence[int] = DEFAULT_HORIZONS,
    ):
        self.seq_len = seq_len
        self.horizons = tuple(int(h) for h in horizons)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MultiHorizonLSTMAttention(
            input_dim=input_dim, horizons=self.horizons
        ).to(self.device)

    def _create_sequences(
        self, X: np.ndarray, y_dict: Optional[Dict[str, np.ndarray]] = None
    ) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
        """Creates sliding window sequence batches [N - seq_len + 1, seq_len, features]."""
        n_samples = len(X)
        if n_samples < self.seq_len:
            raise ValueError(f"Need at least {self.seq_len} samples, got {n_samples}")

        seq_X = np.array(
            [X[i : i + self.seq_len] for i in range(n_samples - self.seq_len + 1)],
            dtype=np.float32,
        )
        if y_dict is None:
            return seq_X, None

        aligned_y = {
            k: np.array(v[self.seq_len - 1 :], dtype=np.float32)
            for k, v in y_dict.items()
        }
        return seq_X, aligned_y

    def train_model(
        self,
        X_train: np.ndarray,
        y_train_df: pd.DataFrame,
        epochs: int = 15,
        batch_size: int = 64,
        lr: float = 0.001,
    ) -> Dict[str, list]:
        """Trains multi-task LSTM using joint BCE + Huber loss across available horizons."""
        self.model.train()
        active_horizons = [
            h
            for h in self.horizons
            if f"target_dir_{h}d" in y_train_df.columns and f"target_ret_{h}d" in y_train_df.columns
        ]
        if not active_horizons:
            raise ValueError("y_train_df must contain at least one target_dir_<h>d / target_ret_<h>d pair")

        y_dict: Dict[str, np.ndarray] = {}
        for h in active_horizons:
            y_dict[f"dir_{h}d"] = y_train_df[f"target_dir_{h}d"].values
            y_dict[f"ret_{h}d"] = y_train_df[f"target_ret_{h}d"].values

        seq_X, seq_y = self._create_sequences(X_train, y_dict)
        tensors = [torch.tensor(seq_X, dtype=torch.float32)]
        for h in active_horizons:
            tensors.append(torch.tensor(seq_y[f"dir_{h}d"], dtype=torch.float32))
            tensors.append(torch.tensor(seq_y[f"ret_{h}d"], dtype=torch.float32))

        loader = DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=True)
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        bce_loss = nn.BCEWithLogitsLoss()
        huber_loss = nn.HuberLoss()

        history = {"loss": []}
        for _ in range(epochs):
            total_loss = 0.0
            for batch in loader:
                bx = batch[0].to(self.device)
                optimizer.zero_grad()
                out = self.model(bx)

                loss = torch.tensor(0.0, device=self.device)
                for idx, h in enumerate(active_horizons):
                    b_dir = batch[1 + 2 * idx].to(self.device)
                    b_ret = batch[2 + 2 * idx].to(self.device)
                    l_dir = bce_loss(out[f"dir_{h}d_logit"], b_dir)
                    l_ret = huber_loss(out[f"ret_{h}d"], b_ret)
                    w_ret = self._RET_LOSS_WEIGHTS.get(h, 0.02)
                    loss = loss + l_dir + (w_ret * l_ret)

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item())

            history["loss"].append(total_loss / max(1, len(loader)))

        return history

    def predict_latest(self, recent_X: np.ndarray) -> Dict[str, Any]:
        """Generate calibrated forecast probabilities & expected returns for all model horizons."""
        self.model.eval()
        if len(recent_X) < self.seq_len:
            raise ValueError(f"Need {self.seq_len} rows of recent data, got {len(recent_X)}")

        window = recent_X[-self.seq_len :]
        input_tensor = torch.tensor(window[np.newaxis, ...], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            out = self.model(input_tensor)

        result: Dict[str, Any] = {}
        for h in self.horizons:
            prob = float(torch.sigmoid(out[f"dir_{h}d_logit"]).cpu().numpy()[0])
            ret = float(out[f"ret_{h}d"].cpu().numpy()[0])
            direction = "BULLISH" if prob >= 0.52 else ("BEARISH" if prob <= 0.48 else "NEUTRAL")
            result[f"horizon_{h}d"] = {
                "prob_up": prob,
                "direction": direction,
                "expected_return_pct": ret,
                "confidence_score": abs(prob - 0.5) * 2.0,
            }
        return result

    def save(self, filepath: str) -> None:
        torch.save(self.model.state_dict(), filepath)

    def load(self, filepath: str) -> None:
        raw_state = torch.load(filepath, map_location=self.device)
        remapped = {}
        legacy_map = {
            "head_dir_1d.": "dir_heads.1.",
            "head_ret_1d.": "ret_heads.1.",
            "head_dir_5d.": "dir_heads.5.",
            "head_ret_5d.": "ret_heads.5.",
        }
        for k, v in raw_state.items():
            new_k = k
            for old_p, new_p in legacy_map.items():
                if k.startswith(old_p):
                    new_k = new_p + k[len(old_p) :]
                    break
            remapped[new_k] = v
        is_exact = set(remapped.keys()) == set(self.model.state_dict().keys())
        self.model.load_state_dict(remapped, strict=is_exact)
        self.model.eval()
