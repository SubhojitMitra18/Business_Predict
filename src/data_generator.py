# src/data_generator.py

import numpy as np
import pandas as pd
from pathlib import Path


def generate_synthetic_data(
    n_days: int = 730,
    n_products: int = 5,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate realistic synthetic supply chain data for multiple products.

    Output columns:
    - date
    - product_id
    - inventory
    - lead_time_days
    - price
    - promotion
    - holiday
    - supplier_delay
    - day_of_week
    - month
    - demand (target variable)
    """

    rng = np.random.default_rng(random_state)

    # Create daily date range (2 years)
    start_date = pd.Timestamp("2023-01-01")
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")

    rows = []

    for product_id in range(1, n_products + 1):
        # Product-specific baseline settings
        base_demand = rng.integers(80, 200)
        base_price = rng.uniform(10, 100)
        base_inventory = rng.integers(500, 2000)
        base_lead_time = rng.integers(2, 10)

        for date in dates:
            day_of_week = date.dayofweek
            month = date.month

            # Weekly demand boost on weekends
            weekly_effect = 1.15 if day_of_week in [5, 6] else 1.0

            # Seasonal increase during Nov-Dec
            seasonal_effect = 1.25 if month in [11, 12] else 1.0

            # Random events
            promotion = int(rng.random() < 0.10)
            holiday = int(rng.random() < 0.03)
            supplier_delay = int(rng.random() < 0.05)

            # Dynamic price fluctuations
            price = base_price * rng.uniform(0.9, 1.1)

            # Lead time increases if supplier delay occurs
            lead_time_days = base_lead_time + (
                supplier_delay * rng.integers(2, 6)
            )

            # Inventory fluctuates around baseline
            inventory = max(
                100,
                base_inventory + rng.integers(-200, 200)
            )

            # Demand generation formula
            demand = (
                base_demand
                * weekly_effect
                * seasonal_effect
                * (1.20 if promotion else 1.0)
                * (1.10 if holiday else 1.0)
                * (0.98 ** (price - base_price))
                + rng.normal(0, 8)
            )

            demand = max(0, round(demand))

            rows.append({
                "date": date,
                "product_id": product_id,
                "inventory": inventory,
                "lead_time_days": lead_time_days,
                "price": round(price, 2),
                "promotion": promotion,
                "holiday": holiday,
                "supplier_delay": supplier_delay,
                "day_of_week": day_of_week,
                "month": month,
                "demand": demand,
            })

    return pd.DataFrame(rows)


def save_dataset(output_path: str = "data/supply_chain_data.csv") -> pd.DataFrame:
    """
    Generate and save the synthetic dataset to CSV.
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_data()
    df.to_csv(output, index=False)

    print(f"Dataset saved to: {output.resolve()}")
    print(f"Dataset shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())

    return df


if __name__ == "__main__":
    save_dataset()