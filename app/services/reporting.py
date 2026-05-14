from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from app.models.base import ModelMetrics
from app.portfolio.optimizer import OptimizationResult


class ReportExporter:
    def export(self, output_dir: str | Path, model_metrics: Iterable[ModelMetrics], opt_result: OptimizationResult) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        metrics_df = pd.DataFrame([m.__dict__ for m in model_metrics])
        weights_df = opt_result.weights.reset_index()
        weights_df.columns = ["symbol", "weight"]
        summary_df = pd.DataFrame([opt_result.summary.__dict__])

        output_file = out / "portfolio_dss_report.xlsx"
        with pd.ExcelWriter(output_file) as writer:
            metrics_df.to_excel(writer, sheet_name="model_metrics", index=False)
            weights_df.to_excel(writer, sheet_name="weights", index=False)
            summary_df.to_excel(writer, sheet_name="portfolio_summary", index=False)
        return output_file
