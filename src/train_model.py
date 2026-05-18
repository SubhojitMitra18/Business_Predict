
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# Import the dataset generator
from src.data_generator import save_dataset


# Feature columns used for model training
FEATURE_COLUMNS = [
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

# Target variable
TARGET_COLUMN = "demand"


def load_or_create_data(csv_path: str = "data/supply_chain_data.csv") -> pd.DataFrame:
    """
    Load the dataset if it exists; otherwise generate it automatically.
    """
    path = Path(csv_path)

    if not path.exists():
        print("Dataset not found. Generating synthetic data...")
        return save_dataset(csv_path)

    print(f"Loading dataset from: {path.resolve()}")
    return pd.read_csv(path, parse_dates=["date"])


def train_model():
    """
    Train an XGBoost model to predict product demand.
    Save the model to models/demand_forecast_model.pkl
    """
    df = load_or_create_data()

    # Time-based split: first 80% for training, last 20% for testing
    split_index = int(len(df) * 0.8)

    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    # Build XGBoost regressor
    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
    )

    print("Training XGBoost model...")
    model.fit(X_train, y_train)

    # Predict on test data
    predictions = model.predict(X_test)

    # Evaluate model
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\nModel Performance")
    print("-" * 40)
    print(f"MAE :  {mae:.2f}")
    print(f"RMSE:  {rmse:.2f}")
    print(f"R²  :  {r2:.4f}")

    # Save model
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "demand_forecast_model.pkl"
    joblib.dump(model, model_path)

    print(f"\nModel saved to: {model_path.resolve()}")

    return model


if __name__ == "__main__":
    train_model()