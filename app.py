from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model, scaler, encoders
model = joblib.load("gb_churn_model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoders.pkl")

# Helper to encode categorical input safely
def encode_value(col, val):
    mapping = encoders[col]['mapping']
    default = encoders[col].get('default', 0)
    return int(mapping.get(val, default))

@app.route("/", methods=["GET"])
def index():
    # provide options for dropdowns from saved classes
    contract_options = encoders['Contract']['classes']
    internet_options = encoders['InternetService']['classes']
    return render_template("index.html",
                           contract_options=contract_options,
                           internet_options=internet_options,
                           prediction=None)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = float(request.form['age'])
        tenure = float(request.form['tenure'])
        monthly = float(request.form['monthly_charges'])
        total = float(request.form['total_charges'])
        contract = request.form['contract']
        internet = request.form['internet']

        # encode categorical
        contract_enc = encode_value('Contract', contract)
        internet_enc = encode_value('InternetService', internet)

        features = np.array([[age, tenure, monthly, total, contract_enc, internet_enc]], dtype=float)
        features_scaled = scaler.transform(features)
        pred = model.predict(features_scaled)[0]
        result = "Churn" if pred == 1 else "No Churn"

        # re-render with prediction
        contract_options = encoders['Contract']['classes']
        internet_options = encoders['InternetService']['classes']
        return render_template("index.html",
                               contract_options=contract_options,
                               internet_options=internet_options,
                               prediction=result)
    except Exception as e:
        contract_options = encoders['Contract']['classes']
        internet_options = encoders['InternetService']['classes']
        return render_template("index.html",
                               contract_options=contract_options,
                               internet_options=internet_options,
                               prediction=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
