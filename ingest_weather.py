"""
Real-time weather ingestion service.

Reads temperature and humidity from Arduino serial output, stores readings in
PostgreSQL, runs short-term ML prediction, writes anomaly results, stores a
1-hour forecast curve, and controls ventilation through a servo motor.

Expected Arduino serial format:
    temperature;humidity
Example:
    28.5;72.1
"""

import os
import time
from datetime import datetime, timedelta, timezone

import joblib
import psycopg2
import serial
from gpiozero import AngularServo


# -----------------------
# CONFIG HELPERS
# -----------------------
def get_env(name: str, default: str | None = None, required: bool = False) -> str:
    """Read an environment variable with optional required validation."""
    value = os.getenv(name, default)
    if required and not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


SERIAL_PORT = get_env("SERIAL_PORT", "/dev/ttyACM0")
BAUD_RATE = int(get_env("BAUD_RATE", "9600"))
INTERVAL_SECONDS = int(get_env("INGEST_INTERVAL_SECONDS", "180"))

TEMP_MODEL_PATH = get_env("TEMP_MODEL_PATH", "models/temperature_forecast_model.pkl")
HUM_MODEL_PATH = get_env("HUM_MODEL_PATH", "models/humidity_forecast_model.pkl")

TEMP_THRESHOLD = float(get_env("TEMP_THRESHOLD", "0.8"))
HUM_THRESHOLD = float(get_env("HUM_THRESHOLD", "2.0"))

SERVO_GPIO_PIN = int(get_env("SERVO_GPIO_PIN", "18"))

DB_CONFIG = {
    "host": get_env("DB_HOST", required=True),
    "port": int(get_env("DB_PORT", "5432")),
    "dbname": get_env("DB_NAME", required=True),
    "user": get_env("DB_USER", required=True),
    "password": get_env("DB_PASSWORD", required=True),
    "sslmode": get_env("DB_SSLMODE", "require"),
}


# -----------------------
# HARDWARE CONTROL
# -----------------------
servo = AngularServo(SERVO_GPIO_PIN, min_angle=0, max_angle=90)


def set_ventilation(pred_temp: float, pred_hum: float) -> str:
    """Set servo angle based on forecasted comfort condition."""
    if pred_temp <= 25 and pred_hum <= 60:
        servo.angle = 0
        return "Closed"

    if pred_temp >= 30 or pred_hum >= 80:
        servo.angle = 90
        return "Fully Open"

    servo.angle = 45
    return "Half Open"


# -----------------------
# AI PREDICTION
# -----------------------
def run_prediction(cur, conn, temp_model, hum_model) -> None:
    """Predict current reading from previous readings and update anomaly fields."""
    cur.execute(
        """
        SELECT id, recorded_at, temperature, humidity
        FROM sensor_readings
        ORDER BY recorded_at DESC
        LIMIT 4;
        """
    )

    rows = cur.fetchall()

    if len(rows) < 4:
        print("Not enough data for prediction.")
        return

    rows = rows[::-1]  # oldest → newest
    historical = rows[:-1]
    current = rows[-1]

    current_id = current[0]
    current_temp = current[2]
    current_hum = current[3]

    X_new = [[
        historical[2][2],  # temp t-3
        historical[1][2],  # temp t-2
        historical[0][2],  # temp t-1
        historical[2][3],  # humidity t-3
        historical[1][3],  # humidity t-2
        historical[0][3],  # humidity t-1
    ]]

    pred_temp = temp_model.predict(X_new)[0]
    pred_hum = hum_model.predict(X_new)[0]

    temp_error = abs(current_temp - pred_temp)
    hum_error = abs(current_hum - pred_hum)

    temp_anomaly = bool(temp_error > TEMP_THRESHOLD)
    hum_anomaly = bool(hum_error > HUM_THRESHOLD)

    cur.execute(
        """
        UPDATE sensor_readings
        SET predicted_temperature = %s,
            temp_error = %s,
            temp_anomaly = %s,
            predicted_humidity = %s,
            hum_error = %s,
            hum_anomaly = %s
        WHERE id = %s;
        """,
        (
            float(pred_temp),
            float(temp_error),
            temp_anomaly,
            float(pred_hum),
            float(hum_error),
            hum_anomaly,
            current_id,
        ),
    )

    conn.commit()
    print("AI prediction updated.")


# -----------------------
# FORECAST CURVE + VENTILATION
# -----------------------
def run_forecast_curve(cur, conn, temp_model, hum_model) -> None:
    """Store recursive 1-hour forecast and log ventilation state."""
    print("Forecast function running...")

    cur.execute(
        """
        SELECT recorded_at, temperature, humidity
        FROM sensor_readings
        ORDER BY recorded_at DESC
        LIMIT 3;
        """
    )

    rows = cur.fetchall()

    if len(rows) < 3:
        print("Not enough data for forecast.")
        return

    rows = rows[::-1]

    temp_history = [r[1] for r in rows]
    hum_history = [r[2] for r in rows]
    base_time = rows[-1][0]

    cur.execute("DELETE FROM sensor_forecast WHERE base_time = %s;", (base_time,))

    print("Inserting forecast...")
    pred_temp = None
    pred_hum = None

    for step in range(1, 21):  # 20 steps × 3 minutes = 1 hour
        X_new = [[
            temp_history[2],
            temp_history[1],
            temp_history[0],
            hum_history[2],
            hum_history[1],
            hum_history[0],
        ]]

        pred_temp = temp_model.predict(X_new)[0]
        pred_hum = hum_model.predict(X_new)[0]

        forecast_time = base_time + timedelta(minutes=3 * step)

        cur.execute(
            """
            INSERT INTO sensor_forecast
            (base_time, forecast_time, predicted_temperature, predicted_humidity)
            VALUES (%s, %s, %s, %s);
            """,
            (base_time, forecast_time, float(pred_temp), float(pred_hum)),
        )

        temp_history = [temp_history[1], temp_history[2], pred_temp]
        hum_history = [hum_history[1], hum_history[2], pred_hum]

    conn.commit()
    print("1-hour forecast curve stored.")

    vent_state = set_ventilation(float(pred_temp), float(pred_hum))
    print("Ventilation:", vent_state)

    cur.execute(
        """
        INSERT INTO ventilation_log
        (base_time, predicted_temperature, predicted_humidity, vent_state)
        VALUES (%s, %s, %s, %s);
        """,
        (base_time, float(pred_temp), float(pred_hum), vent_state),
    )

    conn.commit()
    print("Ventilation log stored.")


# -----------------------
# MAIN LOOP
# -----------------------
def main() -> None:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=5)
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    temp_model = joblib.load(TEMP_MODEL_PATH)
    hum_model = joblib.load(HUM_MODEL_PATH)

    print(f"Weather ingestion running every {INTERVAL_SECONDS} seconds. Press CTRL+C to stop.")

    try:
        while True:
            line = ser.readline().decode("utf-8").strip()

            if not line:
                continue

            print(f"RAW: {line}")

            try:
                temp, hum = map(float, line.split(";"))
                timestamp = datetime.now(timezone.utc)

                cur.execute(
                    """
                    INSERT INTO sensor_readings (temperature, humidity, recorded_at)
                    VALUES (%s, %s, %s);
                    """,
                    (temp, hum, timestamp),
                )

                conn.commit()

                print(
                    f"Saved → {timestamp.isoformat()} | "
                    f"Temp={temp} °C | Humidity={hum} %"
                )

                run_prediction(cur, conn, temp_model, hum_model)
                run_forecast_curve(cur, conn, temp_model, hum_model)

            except Exception as exc:
                print("Parse/DB error:", exc)
                conn.rollback()

            print(f"Sleeping {INTERVAL_SECONDS} seconds...\n")
            time.sleep(INTERVAL_SECONDS)

    except KeyboardInterrupt:
        print("\nStopped by user")

    finally:
        cur.close()
        conn.close()
        ser.close()


if __name__ == "__main__":
    main()
