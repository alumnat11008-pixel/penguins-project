import pickle
from flask import Flask, request, jsonify
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "logreg_penguins.pkl")

with open(MODEL_PATH, "rb") as f:
    dv, scaler, model = pickle.load(f)

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # Convertir entrada a formato esperado por DictVectorizer
    X_dict = [data]

    # Preprocesado
    X_dv = dv.transform(X_dict)
    X_scaled = scaler.transform(X_dv)

    # Predicción
    prediction = model.predict(X_scaled)[0]

    return jsonify({
        "predicted_species": prediction
    })

if __name__ == "__main__":
    app.run(debug=True)

{
  "island": "Biscoe",
  "sex": "Male",
  "bill_length_mm": 45.1,
  "bill_depth_mm": 14.5,
  "flipper_length_mm": 215,
  "body_mass_g": 5000
}

{
  "predicted_species": "Gentoo"
}
