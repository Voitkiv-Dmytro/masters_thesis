from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


@dataclass
class ModelMetrics:
    model_name: str
    symbol: str
    mae: float
    rmse: float
    directional_accuracy: float
    prediction: float


class ForecastModel(Protocol):
    name: str

    def fit_predict(self, dataset: pd.DataFrame, feature_columns: tuple[str, ...]) -> ModelMetrics:
        ...


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float((np.sign(y_true) == np.sign(y_pred)).mean())
