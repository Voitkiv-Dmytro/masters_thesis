from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .base import ModelMetrics, directional_accuracy


class _LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class CustomLSTMForecast:
    name = "Custom LSTM"

    def __init__(
        self,
        lookback: int = 20,
        epochs: int = 40,
        learning_rate: float = 0.0007,
        hidden_size: int = 24,
        num_layers: int = 2,
        dropout: float = 0.25,
        random_state: int = 42,
    ) -> None:
        self.lookback = lookback
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        torch.manual_seed(random_state)

    def _make_sequences(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        seq_X, seq_y = [], []
        for i in range(self.lookback, len(X)):
            seq_X.append(X[i - self.lookback:i])
            seq_y.append(y[i])
        return np.asarray(seq_X, dtype=np.float32), np.asarray(seq_y, dtype=np.float32)

    def fit_predict(self, dataset: pd.DataFrame, feature_columns: tuple[str, ...]) -> ModelMetrics:
        scaler = StandardScaler()
        X_all = scaler.fit_transform(dataset[list(feature_columns)])
        y_all = dataset["target"].to_numpy(dtype=np.float32)
        X_seq, y_seq = self._make_sequences(X_all, y_all)
        if len(X_seq) < 30:
            raise RuntimeError("Not enough samples for LSTM training. Increase history period.")

        split_idx = max(int(len(X_seq) * 0.8), 20)
        X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
        y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]
        if len(X_test) < 5:
            X_train, X_test = X_seq[:-5], X_seq[-5:]
            y_train, y_test = y_seq[:-5], y_seq[-5:]

        train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).unsqueeze(1))
        train_loader = DataLoader(train_ds, batch_size=min(32, len(train_ds)), shuffle=True)

        model = _LSTMRegressor(X_train.shape[2], self.hidden_size, self.num_layers, self.dropout)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        model.train()
        for _ in range(self.epochs):
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                preds = model(batch_X)
                loss = loss_fn(preds, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        model.eval()
        with torch.no_grad():
            test_preds = model(torch.from_numpy(X_test)).squeeze(1).numpy()
            latest_input = torch.from_numpy(X_seq[-1:])
            latest_pred = float(model(latest_input).item())

        return ModelMetrics(
            model_name=self.name,
            symbol="",
            mae=float(mean_absolute_error(y_test, test_preds)),
            rmse=float(np.sqrt(mean_squared_error(y_test, test_preds))),
            directional_accuracy=directional_accuracy(y_test, test_preds),
            prediction=latest_pred,
        )
