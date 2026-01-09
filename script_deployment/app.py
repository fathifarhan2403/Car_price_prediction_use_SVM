import pickle
from flask import Flask, request, jsonify
import pandas as pd

app = Flask(__name__)

# Load model
with open("model/pandas_carprice.pkl", "rb") as f:
    model = pickle.load(f)

# Kolom yang diharapkan model (samakan dengan waktu training!)
FEATURES = [
    "Year",
    "Kilometers_Driven",
    "Mileage_kmpl",
    "Engine_CC",
    "Power_bhp",
    "Seats",
    "Location",
    "Fuel_Type",
    "Transmission",
    "Owner_Type",
]

@app.route("/", methods=["GET"])
def hello_world():
    return jsonify({"status": "Success", "message": "Hello, World!"}), 200

@app.route("/sapa", methods=["GET"])
def sapa_nama():
    nama = request.args.get("nama", default="Sembiring", type=str)
    job = request.args.get("job", default="Data Scientist", type=str)
    return jsonify({"status": "Success", "message": f"Hello {nama}, you are a {job}"}), 200

@app.route("/predict", methods=["GET"])
def predict():
    # Ambil input dari query params (browser-friendly)
    data = {
        "Year": request.args.get("Year", default=0, type=int),
        "Kilometers_Driven": request.args.get("Kilometers_Driven", default=0, type=float),
        "Mileage_kmpl": request.args.get("Mileage_kmpl", default=0, type=float),
        "Engine_CC": request.args.get("Engine_CC", default=0, type=float),
        "Power_bhp": request.args.get("Power_bhp", default=0, type=float),
        "Seats": request.args.get("Seats", default=0, type=int),
        "Location": request.args.get("Location", default="Delhi", type=str),
        "Fuel_Type": request.args.get("Fuel_Type", default="Petrol", type=str),
        "Transmission": request.args.get("Transmission", default="Manual", type=str),
        "Owner_Type": request.args.get("Owner_Type", default="First", type=str),
    }

    # Buat 1-row DataFrame (ini yang benar)
    df = pd.DataFrame([data], columns=FEATURES)

    # Predict
    pred = model.predict(df)

    return jsonify({
        "status": "Success",
        "input": data,
        "prediction": float(pred[0])
    }), 200

@app.route("/predict_json", methods=["POST"])
def predict_json():
    # Ambil JSON body
    payload = request.get_json(silent=True) or {}

    # Validasi minimal (pakai default jika kosong)
    data = {
        "Year": int(payload.get("Year", 0)),
        "Kilometers_Driven": float(payload.get("Kilometers_Driven", 0)),
        "Mileage_kmpl": float(payload.get("Mileage_kmpl", 0)),
        "Engine_CC": float(payload.get("Engine_CC", 0)),
        "Power_bhp": float(payload.get("Power_bhp", 0)),
        "Seats": int(payload.get("Seats", 0)),
        "Location": str(payload.get("Location", "Delhi")),
        "Fuel_Type": str(payload.get("Fuel_Type", "Petrol")),
        "Transmission": str(payload.get("Transmission", "Manual")),
        "Owner_Type": str(payload.get("Owner_Type", "First")),
    }

    df = pd.DataFrame([data], columns=FEATURES)
    pred = model.predict(df)

    return jsonify({
        "status": "Success",
        "input": data,
        "prediction": float(pred[0])
    }), 200

if __name__ == "__main__":
    app.run(debug=True)
