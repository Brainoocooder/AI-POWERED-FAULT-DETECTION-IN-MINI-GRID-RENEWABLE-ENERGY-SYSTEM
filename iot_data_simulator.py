import requests
import random
import time
import os

url = os.getenv("SIM_TARGET_URL", "http://127.0.0.1:5000/predict")

while True:
    data = {
        "panel_voltage": round(random.uniform(17.0, 19.0), 2),
        "panel_current": round(random.uniform(3.0, 7.0), 2),
        "battery_voltage": round(random.uniform(11.5, 13.8), 2),
        "inverter_temp": round(random.uniform(25, 65), 2),
        "load_current": round(random.uniform(1.0, 6.0), 2),
    }

    try:
        response = requests.post(url, json=data)
        print("Sent:", data, "| Prediction:", response.json())
    except Exception as e:
        print("Error sending data:", e)

    time.sleep(2)