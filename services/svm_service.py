import pickle
from flask import Flask, request, jsonify

# Cargar modelo SVM entrenado
with open("../models/svm_penguins.pkl", "rb") as f:
    dv, scaler, model = pickle.load(f)


app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # Convertir entrada a lista de diccionarios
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
