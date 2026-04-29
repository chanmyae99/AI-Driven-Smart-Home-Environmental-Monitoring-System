"""
Standalone AI prediction and anomaly detection service.

Reads the latest sensor readings from PostgreSQL, predicts temperature and
humidity using trained models, calculates prediction errors, and updates the
same database row with anomaly results.
"""

import os
import time
import traceback
from urllib.parse import quote_plus

import joblib
import pandas as pd
from sqlalchemy import create_engine, text


# ==========================
# CONFIG HELPERS
# ==========================
def get_env(name: str, default: str | None = None, required: bool = False) -> str:
    """Read an environment variable with optional required validation."""
    value = os.getenv(name, default)
    if required and not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


DB_USER = get_env("DB_USER", required=True)
DB_PASSWORD = quote_plus(get_env("DB_PASSWORD", required=True))
DB_HOST = get_env("DB_HOST", required=True)
DB_PORT = get_env("DB_PORT", "5432")
DB_NAME = get_env("DB_NAME", required=True)
DB_SSLMODE = get_env("DB_SSLMODE", "require")

TEMP_THRESHOLD = float(get_env("TEMP_THRESHOLD", "0.8"))
HUM_THRESHOLD = float(get_env("HUM_THRESHOLD", "2.0"))
INTERVAL_SECONDS = int(get_env("PREDICT_INTERVAL_SECONDS", "60"))

TEMP_MODEL_PATH = get_env("TEMP_MODEL_PATH", "models/temperature_forecast_model.pkl")
HUM_MODEL_PATH = get_env("HUM_MODEL_PATH", "models/humidity_forecast_model.pkl")


# ==========================
# LOAD MODELS
# ==========================
temp_model = joblib.load(TEMP_MODEL_PATH)
hum_model = joblib.load(HUM_MODEL_PATH)


# ==========================
# CONNECT DATABASE
# ==========================
DATABASE_URL = (
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    f"?sslmode={DB_SSLMODE}"
)
engine = create_engine(DATABASE_URL)

print("Weather AI service started...")


# ==========================
# CONTINUOUS LOOP
# ==========================
def run_once() -> None:
    """Run one prediction-update cycle."""
    query = """
    SELECT recorded_at, temperature, humidity
    FROM sensor_readings
    ORDER BY recorded_at DESC
    LIMIT 4;
    """

    df_recent = pd.read_sql(query, engine)

    if len(df_recent) < 4:
        print("Not enough data yet...")
        return

    df_recent = df_recent.iloc[::-1]  # oldest → newest

    historical = df_recent.iloc[:-1]
    current = df_recent.iloc[-1]

    actual_temp = current["temperature"]
    actual_hum = current["humidity"]

    X_new = [[
        historical.iloc[2]["temperature"],
        historical.iloc[1]["temperature"],
        historical.iloc[0]["temperature"],
        historical.iloc[2]["humidity"],
        historical.iloc[1]["humidity"],
        historical.iloc[0]["humidity"],
    ]]

    pred_temp = temp_model.predict(X_new)[0]
    pred_hum = hum_model.predict(X_new)[0]

    temp_error = abs(actual_temp - pred_temp)
    hum_error = abs(actual_hum - pred_hum)

    temp_anomaly = temp_error > TEMP_THRESHOLD
    hum_anomaly = hum_error > HUM_THRESHOLD

    print("----")
    print(
        f"Temp: {actual_temp:.2f} | Pred: {pred_temp:.2f} | "
        f"Err: {temp_error:.3f} | Anomaly: {temp_anomaly}"
    )
    print(
        f"Hum : {actual_hum:.2f} | Pred: {pred_hum:.2f} | "
        f"Err: {hum_error:.3f} | Anomaly: {hum_anomaly}"
    )

    update_query = text(
        """
        UPDATE sensor_readings
        SET predicted_temperature = :pred_temp,
            temp_error = :temp_error,
            temp_anomaly = :temp_anomaly,
            predicted_humidity = :pred_hum,
            hum_error = :hum_error,
            hum_anomaly = :hum_anomaly
        WHERE recorded_at = :recorded_at;
        """
    )

    with engine.connect() as conn:
        conn.execute(
            update_query,
            {
                "pred_temp": float(pred_temp),
                "temp_error": float(temp_error),
                "temp_anomaly": bool(temp_anomaly),
                "pred_hum": float(pred_hum),
                "hum_error": float(hum_error),
                "hum_anomaly": bool(hum_anomaly),
                "recorded_at": current["recorded_at"],
            },
        )
        conn.commit()

    print("Database updated successfully.")


def main() -> None:
    while True:
        try:
            run_once()
        except Exception:
            print("Error occurred:")
            traceback.print_exc()

        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
