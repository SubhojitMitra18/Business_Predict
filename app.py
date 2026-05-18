# app.py

from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

from src.train_model import FEATURE_COLUMNS
from src.simulator import simulate_scenario
from src.recommender import generate_recommendations
from src.summary import generate_executive_summary
from src.explanability import create_shap_summary

# Initialize Flask application
app = Flask(__name__)

# File paths
MODEL_PATH = Path("models/demand_forecast_model.pkl")
DATA_PATH = Path("data/supply_chain_data.csv")


def load_model():
    """
    Load the trained XGBoost model.
    Raise an error if the model file does not exist.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found.\n"
            "Please run:\n"
            "1. python src/data_generator.py\n"
            "2. python src/train_model.py"
        )

    return joblib.load(MODEL_PATH)


def load_data():
    """
    Load the dataset used for SHAP explainability.
    """
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


# Load model and dataset once when the application starts
model = load_model()
df = load_data()


@app.route("/", methods=["GET", "POST"])
def index():
    """
    Main dashboard page.
    Handles user input, simulation, recommendations,
    executive summary, and optional SHAP explainability.
    """
    result = None
    recommendations = []
    executive_summary = ""
    shap_image = None

    if request.method == "POST":
        # Read form inputs
        product_id = int(request.form["product_id"])
        inventory = int(request.form["inventory"])
        lead_time_days = int(request.form["lead_time_days"])
        price = float(request.form["price"])

        # Checkbox inputs
        promotion = 1 if request.form.get("promotion") else 0
        holiday = 1 if request.form.get("holiday") else 0
        supplier_delay = 1 if request.form.get("supplier_delay") else 0
        generate_shap = True if request.form.get("generate_shap") else False

        # Dropdown inputs
        day_of_week = int(request.form["day_of_week"])
        month = int(request.form["month"])

        # Run AI simulation
        result = simulate_scenario(
            model=model,
            product_id=product_id,
            inventory=inventory,
            lead_time_days=lead_time_days,
            price=price,
            promotion=promotion,
            holiday=holiday,
            supplier_delay=supplier_delay,
            day_of_week=day_of_week,
            month=month,
        )

        # Generate recommendations
        recommendations = generate_recommendations(result)

        # Generate executive summary
        executive_summary = generate_executive_summary(
            result,
            recommendations
        )

        # Generate SHAP feature importance chart
        if generate_shap and df is not None:
            create_shap_summary(
                model=model,
                sample_features=df[FEATURE_COLUMNS],
                output_path="static/shap_summary.png"
            )
            shap_image = "shap_summary.png"

    # Render HTML template
    return render_template(
        "index.html",
        result=result,
        recommendations=recommendations,
        executive_summary=executive_summary,
        shap_image=shap_image
    )


if __name__ == "__main__":
    # Start Flask development server
    app.run(debug=True)