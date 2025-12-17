import requests
import json
import time

# URLs dels serveis
SERVICES = {
    "Logistic Regression": "http://127.0.0.1:5000/predict",
    "KNN": "http://127.0.0.1:5001/predict",
    "SVM": "http://127.0.0.1:5002/predict",
    "Decision Tree": "http://127.0.0.1:5003/predict"
}

# Dues mostres de pingüins
SAMPLES = [
    {
        "island": "Biscoe",
        "sex": "Male",
        "bill_length_mm": 45.1,
        "bill_depth_mm": 14.5,
        "flipper_length_mm": 215,
        "body_mass_g": 5000
    },
    {
        "island": "Dream",
        "sex": "Female",
        "bill_length_mm": 39.5,
        "bill_depth_mm": 17.4,
        "flipper_length_mm": 186,
        "body_mass_g": 3800
    }
]

def main():
    for model_name, url in SERVICES.items():
        print("=" * 50)
        print(f"Model: {model_name}")
        print("=" * 50)

        for i, sample in enumerate(SAMPLES, start=1):
            print(f"\nPetición {i}:")
            print(json.dumps(sample, indent=2))

            try:
                response = requests.post(url, json=sample)
                response.raise_for_status()

                result = response.json()
                print("Respuesta:")
                print(json.dumps(result, indent=2))

            except requests.exceptions.RequestException as e:
                print("Error en la petición:", e)

            time.sleep(1)

        print("\n")

if __name__ == "__main__":
    main()
