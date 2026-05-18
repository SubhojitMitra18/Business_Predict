# src/explainability.py

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Required for headless servers like Render

import matplotlib.pyplot as plt
import pandas as pd
import shap


def create_shap_summary(
    model,
    sample_features: pd.DataFrame,
    output_path: str = "static/shap_summary.png",
    max_display: int = 10,
) -> Optional[str]:
    """
    Generate a SHAP summary plot.
    If SHAP fails on Render, automatically create a feature importance chart.
    """

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    try:
        print("Generating SHAP summary...")

        # Small sample to reduce memory usage on Render
        sample = sample_features.sample(
            n=min(50, len(sample_features)),
            random_state=42
        )

        explainer = shap.Explainer(model)
        shap_values = explainer(sample)

        plt.clf()
        plt.figure(figsize=(10, 6))

        shap.summary_plot(
            shap_values,
            sample,
            show=False,
            max_display=max_display
        )

        plt.tight_layout()
        plt.savefig(output, dpi=300, bbox_inches="tight")
        plt.close("all")

        print("SHAP plot generated successfully.")

    except Exception as e:
        print(f"SHAP failed on Render: {e}")
        print("Falling back to XGBoost feature importance plot...")

        plt.clf()
        plt.figure(figsize=(10, 6))

        feature_names = list(sample_features.columns)
        importances = model.feature_importances_

        sorted_idx = importances.argsort()

        plt.barh(
            [feature_names[i] for i in sorted_idx],
            [importances[i] for i in sorted_idx]
        )

        plt.xlabel("Importance")
        plt.title("Model Feature Importance (Fallback)")

        plt.tight_layout()
        plt.savefig(output, dpi=300, bbox_inches="tight")
        plt.close("all")

        print("Fallback feature importance plot generated successfully.")

    if output.exists():
        return output.name  # "shap_summary.png"

    return None