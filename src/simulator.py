# src/simulator.py

from typing import Dict, Any
import pandas as pd


def simulate_scenario(
    model,
    product_id: int,
    inventory: int,
    lead_time_days: int,
    price: float,
    promotion: int = 0,
    holiday: int = 0,
    supplier_delay: int = 0,
    day_of_week: int = 0,
    month: int = 1,
) -> Dict[str, Any]:
    """
    Simulate a business scenario and predict future demand.

    Parameters
    ----------
    model : trained XGBoost model
    product_id : int
    inventory : int
    lead_time_days : int
    price : float
    promotion : int (0 or 1)
    holiday : int (0 or 1)
    supplier_delay : int (0 or 1)
    day_of_week : int (0=Monday, 6=Sunday)
    month : int (1-12)

    Returns
    -------
    dict containing:
    - predicted_demand
    - stockout_risk
    - estimated_revenue
    - inventory_gap
    """

    # Create a single-row DataFrame using the same feature columns
    features = pd.DataFrame([{
        "product_id": product_id,
        "inventory": inventory,
        "lead_time_days": lead_time_days,
        "price": price,
        "promotion": promotion,
        "holiday": holiday,
        "supplier_delay": supplier_delay,
        "day_of_week": day_of_week,
        "month": month,
    }])

    # Predict demand
    predicted_demand = float(model.predict(features)[0])

    # Business calculations
    stockout_risk = predicted_demand > inventory
    inventory_gap = max(0.0, predicted_demand - inventory)
    estimated_revenue = predicted_demand * price

    # Return rounded outputs
    return {
        "predicted_demand": round(predicted_demand, 2),
        "stockout_risk": stockout_risk,
        "estimated_revenue": round(estimated_revenue, 2),
        "inventory_gap": round(inventory_gap, 2),
    }


if __name__ == "__main__":
    # Quick test (requires trained model)
    import joblib

    model = joblib.load("models/demand_forecast_model.pkl")

    result = simulate_scenario(
        model=model,
        product_id=1,
        inventory=120,
        lead_time_days=5,
        price=45.0,
        promotion=1,
        holiday=0,
        supplier_delay=1,
        day_of_week=5,  # Saturday
        month=12,       # December
    )

    print("Simulation Result:")
    for key, value in result.items():
        print(f"{key}: {value}")