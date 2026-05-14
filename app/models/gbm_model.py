from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .base import ModelMetrics, directional_accuracy


class GradientBoostingForecast:
    name = "Gradient Boosting"

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state

    def fit_predict(self, dataset: pd.DataFrame, feature_columns: tuple[str, ...]) -> ModelMetrics:
        split_idx = max(int(len(dataset) * 0.8), 30)
        train = dataset.iloc[:split_idx]
        test = dataset.iloc[split_idx:]
        if len(test) < 5:
            test = dataset.iloc[-5:]
            train = dataset.iloc[:-5]

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=200,
                        learning_rate=0.02,
                        max_depth=2,
                        min_samples_leaf=5,
                        subsample=0.8,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        X_train = train[list(feature_columns)]
        y_train = train["target"]
        X_test = test[list(feature_columns)]
        y_test = test["target"]
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        latest_pred = float(pipeline.predict(dataset[list(feature_columns)].tail(1))[0])
        return ModelMetrics(
            model_name=self.name,
            symbol="",
            mae=float(mean_absolute_error(y_test, preds)),
            rmse=float(np.sqrt(mean_squared_error(y_test, preds))),
            directional_accuracy=directional_accuracy(y_test.to_numpy(), preds),
            prediction=latest_pred,
        )
