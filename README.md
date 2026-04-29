# AI-Driven Smart Home Environmental Monitoring System

Enhancing Energy Efficiency and Elderly Care in Singapore

---

## Overview

This project presents an end-to-end IoT and AI system designed to monitor indoor environmental conditions, perform short-term forecasting, detect anomalies, and automatically adjust ventilation.

Built for Singapore’s tropical climate, the system addresses challenges such as high indoor heat and humidity, heavy reliance on air-conditioning, and the lack of real-time monitoring for elderly individuals living alone.

The system adopts a hybrid edge–cloud architecture, enabling fast, reliable, and intelligent decision-making directly within the home environment.

---

## Key Features

* Real-time data collection using environmental sensors connected to Arduino
* Edge AI forecasting using Random Forest models deployed on Raspberry Pi
* Anomaly detection based on prediction error thresholds
* Automated ventilation control using a servo motor
* Cloud-based time-series storage using Azure PostgreSQL
* Remote monitoring dashboard with real-time visualization and alerts (Grafana)

---

## System Architecture

The system follows a hybrid edge–cloud design:

<img width="1260" height="532" alt="image" src="https://github.com/user-attachments/assets/72c347b9-93a3-4378-a13b-3e6e20d7e560" />


Edge Layer (Home Environment)

* Sensor data collection (Arduino)
* Data ingestion and preprocessing (Raspberry Pi)
* Local machine learning inference (forecasting and anomaly detection)
* Actuator control (ventilation)

Cloud Layer

* Centralized database (Azure PostgreSQL)
* Data storage and historical tracking

Application Layer

* Dashboard for visualization and alerting (Grafana)

---

## Data Pipeline

```id="p0k3xa"
Sensors → Arduino → Raspberry Pi (Edge AI)
        → Data Cleaning → Prediction → Anomaly Detection
        → Cloud Database → Dashboard → Actuator Control
```

---

## Machine Learning Approach

Model Type: Random Forest Regressor
Inputs: Last 3 temperature and humidity readings (autoregressive features)
Outputs: Next-step prediction (temperature and humidity)
Deployment: Edge inference on Raspberry Pi

Performance:

Temperature Model

* MAE: 0.23°C
* R²: 0.87

Humidity Model

* MAE: 0.12%
* R²: 0.99

---

## Anomaly Detection

Anomalies are detected using prediction error:

Error = |Actual − Predicted|

Thresholds:

* Temperature: 0.8°C
* Humidity: 2.0%

This allows the system to detect abnormal environmental deviations in real time.

---

## Smart Comfort Index

A comfort index is used to evaluate indoor environmental conditions:

| Temperature Range | Comfort Level  |
| ----------------- | -------------- |
| < 24°C            | Cool           |
| 24–27°C           | Comfortable    |
| 27–30°C           | Warm           |
| > 30°C            | High Heat Risk |

Control logic:

* Temperature > 27°C → Cooling recommended
* Humidity > 75% → Ventilation increased

---

## Technology Stack

Languages and Frameworks

* Python
* Scikit-learn

IoT and Hardware

* Arduino R4
* Raspberry Pi
* Temperature and humidity sensors
* Servo motor

Data Engineering

* PostgreSQL (Azure)
* ETL pipelines

Visualization

* Grafana

Tools

* Joblib
* SQLAlchemy
* PySerial

---

## Project Structure

```id="rzg7q0"
AI-Driven-Smart-Home-Environmental-Monitoring-System/
│
├── notebooks/          # EDA and model development
├── src/
│   ├── ingest/         # Sensor data ingestion
│   ├── prediction/     # ML inference and anomaly detection
│   └── control/        # Ventilation logic
├── models/             # Trained models
├── slides/             # Project presentation
├── docs/               # Architecture diagrams
├── requirements.txt
└── README.md
```

---

## Use Cases

* Smart home automation
* Elderly monitoring and safety
* Energy efficiency optimization
* Smart Nation applications

---

## Impact

* Reduces unnecessary air-conditioning usage
* Maintains safer indoor comfort levels
* Enables remote monitoring for elderly care
* Encourages data-driven home management

---

## Future Enhancements

* Integration of additional sensors such as CO₂ and PM2.5
* Expanded comfort index incorporating air quality
* Fully automated smart air-conditioning control
* Forecast-driven energy optimization


---

## Summary

This project demonstrates a practical integration of IoT, data engineering, and machine learning to solve real-world challenges in smart home environments, particularly in the context of Singapore’s climate and ageing population.

---
