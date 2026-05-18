# src/explainability.py

from pathlib import Path
from typing import Optional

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
    Generate a SHAP summary plot to explain feature importance.

    Parameters
    ----------
    model : trained XGBoost model
    sample_features : pd.DataFrame
        Feature dataset used to compute SHAP values
    output_path : str
        Where to save the generated image
    max_display : int
        Maximum number of features to display

    Returns
    -------
    str
        Path to the saved image
    """

    # Ensure output directory exists
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    print("Computing SHAP values...")

    # Create SHAP explainer
    explainer = shap.Explainer(model)

    # Use a subset of data for faster computation
    sample = sample_features.sample(
        n=min(500, len(sample_features)),
        random_state=42
    )

    # Compute SHAP values
    shap_values = explainer(sample)

    # Create summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        sample,
        show=False,
        max_display=max_display
    )

    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"SHAP summary saved to: {output.resolve()}")

    return str(output)


if __name__ == "__main__":
    # Optional standalone test
    import joblib

    model = joblib.load("models/demand_forecast_model.pkl")

    df = pd.read_csv("data/supply_chain_data.csv")

    feature_columns = [
        "product_id",
        "inventory",
        "lead_time_days",
        "price",
        "promotion",
        "holiday",
        "supplier_delay",
        "day_of_week",
        "month",
    ]

    create_shap_summary(
        model=model,
        sample_features=df[feature_columns]
    )