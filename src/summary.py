# src/executive_summary.py

from typing import Dict, List


def generate_executive_summary(
    simulation_result: Dict,
    recommendations: List[str]
) -> str:
    """
    Create an executive-friendly narrative summary from
    the simulation outputs and recommendations.
    """

    predicted_demand = simulation_result["predicted_demand"]
    stockout_risk = simulation_result["stockout_risk"]
    estimated_revenue = simulation_result["estimated_revenue"]
    inventory_gap = simulation_result["inventory_gap"]

    # Risk statement
    if stockout_risk:
        risk_text = "There is a significant risk of stockout."
        gap_text = (
            f"An additional {inventory_gap:.0f} units "
            "should be secured immediately."
        )
    else:
        risk_text = (
            "Current inventory is sufficient to satisfy "
            "expected demand."
        )
        gap_text = "No immediate replenishment is required."

    # Build summary
    summary = f"""
Executive Summary
=================

Predicted demand for the selected scenario is {predicted_demand:.1f} units.

Estimated revenue opportunity is ${estimated_revenue:,.2f}.

{risk_text}

{gap_text}

Recommended Actions:
"""

    for idx, recommendation in enumerate(recommendations, start=1):
        summary += f"\n{idx}. {recommendation}"

    return summary.strip()


if __name__ == "__main__":
    sample_result = {
        "predicted_demand": 185.4,
        "stockout_risk": True,
        "estimated_revenue": 8343.0,
        "inventory_gap": 65.4,
    }

    sample_recommendations = [
        "Increase inventory by 65 units to avoid stockouts.",
        "Activate backup suppliers or expedite replenishment.",
        "Use this scenario to compare pricing and supply strategies."
    ]

    print(
        generate_executive_summary(
            sample_result,
            sample_recommendations
        )
    )