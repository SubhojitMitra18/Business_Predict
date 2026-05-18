# src/recommender.py

from typing import Dict, List


def generate_recommendations(simulation_result: Dict) -> List[str]:
    """
    Generate business recommendations based on the simulation results.

    Input Example:
    {
        "predicted_demand": 185.4,
        "stockout_risk": True,
        "estimated_revenue": 8343.0,
        "inventory_gap": 65.4
    }

    Returns:
        List[str] containing actionable recommendations.
    """

    recommendations = []

    predicted_demand = simulation_result["predicted_demand"]
    stockout_risk = simulation_result["stockout_risk"]
    inventory_gap = simulation_result["inventory_gap"]
    estimated_revenue = simulation_result["estimated_revenue"]

    # Inventory recommendations
    if stockout_risk:
        recommendations.append(
            f"Increase inventory by at least {inventory_gap:.0f} units to avoid stockouts."
        )
        recommendations.append(
            "Activate backup suppliers or expedite replenishment."
        )
    else:
        recommendations.append(
            "Current inventory is sufficient to meet expected demand."
        )

    # Revenue opportunity
    if estimated_revenue > 10000:
        recommendations.append(
            "High revenue opportunity detected. Maintain promotional and logistics support."
        )

    # Demand intensity
    if predicted_demand > 250:
        recommendations.append(
            "Demand spike detected. Monitor warehouse and transportation capacity."
        )
    elif predicted_demand < 80:
        recommendations.append(
            "Demand is relatively low. Consider reducing reorder quantities."
        )

    # Strategic recommendation
    recommendations.append(
        "Use this scenario to compare pricing, promotion, and supply strategies."
    )

    return recommendations


if __name__ == "__main__":
    sample_result = {
        "predicted_demand": 185.4,
        "stockout_risk": True,
        "estimated_revenue": 8343.0,
        "inventory_gap": 65.4,
    }

    print("Recommendations:")
    for rec in generate_recommendations(sample_result):
        print(f"- {rec}")