
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import pickle
import os
import logging
import traceback

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)

MODEL_PATH = "dnn_solar_jordan_improved.keras"
SCALER_X_PATH = "scaler_X.pkl"
SCALER_Y_PATH = "scaler_y.pkl"


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

# تحميل الموديل والمقاييس
try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    logging.info(" Model loaded successfully.")
except Exception as e:
    logging.error(f" Failed to load model: {e}")
    model = None

try:
    scaler_X = load_pickle(SCALER_X_PATH)
    logging.info("Scaler_X loaded successfully.")
except Exception as e:
    logging.error(f" Failed to load scaler_X: {e}")
    scaler_X = None

try:
    scaler_y = load_pickle(SCALER_Y_PATH)
    logging.info(" Scaler_y loaded successfully.")
except Exception as e:
    logging.warning(f"⚠️ Failed to load scaler_y: {e}")
    scaler_y = None

FEATURE_ORDER = [
    "GHI",
    "DNI",
    "DHI",
    "Temperature",
    "Wind Speed",
    "Humidity",
    "Pressure",
    "Hour",
    "Day of Week",
    "Month"
]

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "expected_features": FEATURE_ORDER
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if model is None:
            return jsonify({"error": "model not loaded"}), 500

        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "no JSON body"}), 400

        # استخراج القيم المطلوبة بنفس الترتيب الجديد
        try:
            X_values = [float(data[feat]) for feat in FEATURE_ORDER]
        except KeyError as e:
            return jsonify({"error": f"missing feature: {str(e)}"}), 400

        X = np.array(X_values).reshape(1, -1)

        if scaler_X is not None:
            X_scaled = scaler_X.transform(X)
        else:
            X_scaled = X

        pred_scaled = model.predict(X_scaled)

        if scaler_y is not None:
            y_pred = scaler_y.inverse_transform(pred_scaled).flatten().tolist()
        else:
            y_pred = pred_scaled.flatten().tolist()

        return jsonify({
            "prediction": y_pred,
            "features_used": dict(zip(FEATURE_ORDER, X_values))
        })

    except Exception as e:
        logging.error("Prediction error: %s", traceback.format_exc())
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)