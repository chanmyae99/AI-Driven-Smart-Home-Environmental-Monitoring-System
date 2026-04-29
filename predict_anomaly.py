

import time
import joblib
import pandas as pd
from sqlalchemy import create_engine, text
import traceback

# ==========================
# CONFIG
# ==========================
DB_USER = "weatheradmin"
DB_PASSWORD = "ChanMyae123"
DB_HOST = "weatherstation.postgres.database.azure.com"
DB_NAME = "weather"

TEMP_THRESHOLD = 0.8
HUM_THRESHOLD = 2.0  # adjust later after calculation

INTERVAL_SECONDS = 60

# ==========================
# LOAD MODELS
# ==========================
temp_model = joblib.load("/home/kocha/models/temperature_forecast_model.pkl")
hum_model  = joblib.load("/home/kocha/models/humidity_forecast_model.pkl")

# ==========================
# CONNECT DATABASE
# ==========================
engine = create_engine(
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}/{DB_NAME}"
)

print("Weather AI service started...")

# ==========================
# CONTINUOUS LOOP
# ==========================
while True:
    try:
        query = """
        SELECT recorded_at, temperature, humidity
        FROM sensor_readings
        ORDER BY recorded_at DESC
        LIMIT 4;
        """

        df_recent = pd.read_sql(query, engine)

        if len(df_recent) < 4:
            print("Not enough data yet...")
            time.sleep(INTERVAL_SECONDS)
            continue

        # Reverse order (oldest → newest)
        df_recent = df_recent.iloc[::-1]

        historical = df_recent.iloc[:-1]
        current = df_recent.iloc[-1]

        actual_temp = current["temperature"]
        actual_hum  = current["humidity"]

        # ==========================
        # BUILD FEATURES (6 inputs)
        # ==========================
        X_new = [[
            historical.iloc[2]["temperature"],
            historical.iloc[1]["temperature"],
            historical.iloc[0]["temperature"],
            historical.iloc[2]["humidity"],
            historical.iloc[1]["humidity"],
            historical.iloc[0]["humidity"]
        ]]

        # ==========================
        # PREDICT
        # ==========================
        pred_temp = temp_model.predict(X_new)[0]
        pred_hum  = hum_model.predict(X_new)[0]

        # ==========================
        # ANOMALY DETECTION
        # ==========================
        temp_error = abs(actual_temp - pred_temp)
        hum_error  = abs(actual_hum - pred_hum)

        temp_anomaly = temp_error > TEMP_THRESHOLD
        hum_anomaly  = hum_error > HUM_THRESHOLD

        print("----")
        print(f"Temp: {actual_temp:.2f} | Pred: {pred_temp:.2f} | Err: {temp_error:.3f} | Anomaly: {temp_anomaly}")
        print(f"Hum : {actual_hum:.2f} | Pred: {pred_hum:.2f} | Err: {hum_error:.3f} | Anomaly: {hum_anomaly}")

        # ==========================
        # UPDATE DATABASE
        # ==========================
        update_query = text("""
        UPDATE sensor_readings
        SET predicted_temperature = :pred_temp,
            temp_error = :temp_error,
            temp_anomaly = :temp_anomaly,
            predicted_humidity = :pred_hum,
            hum_error = :hum_error,
            hum_anomaly = :hum_anomaly
        WHERE recorded_at = :recorded_at;
        """)

        with engine.connect() as conn:
            conn.execute(update_query, {
                "pred_temp": float(pred_temp),
                "temp_error": float(temp_error),
                "temp_anomaly": bool(temp_anomaly),
                "pred_hum": float(pred_hum),
                "hum_error": float(hum_error),
                "hum_anomaly": bool(hum_anomaly),
                "recorded_at": current["recorded_at"]
            })
            conn.commit()

        print("Database updated successfully.")

    except Exception as e:
        print("Error occurred:")
        traceback.print_exc()

    time.sleep(INTERVAL_SECONDS)

