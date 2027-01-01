import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_svc.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

FEATURES = [
    "age",
    "anaemia",
    "creatinine_phosphokinase",
    "diabetes",
    "ejection_fraction",
    "high_blood_pressure",
    "platelets",
    "serum_creatinine",
    "serum_sodium",
    "sex",
    "smoking",
    "time",
]

FIELD_INFO = [
    {"name": "age", "label": "Age", "unit": "years", "kind": "number", "step": "any", "min": "1", "max": "120"},
    {"name": "anaemia", "label": "Anaemia", "unit": "Does the patient have anaemia?", "kind": "select", "choices": [("0", "No"), ("1", "Yes")]},
    {"name": "creatinine_phosphokinase", "label": "Creatinine Phosphokinase (CPK)", "unit": "mcg/L", "kind": "number", "step": "any", "min": "0"},
    {"name": "diabetes", "label": "Diabetes", "unit": "Does the patient have diabetes?", "kind": "select", "choices": [("0", "No"), ("1", "Yes")]},
    {"name": "ejection_fraction", "label": "Ejection Fraction", "unit": "%", "kind": "number", "step": "any", "min": "1", "max": "100"},
    {"name": "high_blood_pressure", "label": "High Blood Pressure", "unit": "Does the patient have high blood pressure?", "kind": "select", "choices": [("0", "No"), ("1", "Yes")]},
    {"name": "platelets", "label": "Platelets", "unit": "kiloplatelets/mL (enter the dataset value, e.g. 265000)", "kind": "number", "step": "any", "min": "0"},
    {"name": "serum_creatinine", "label": "Serum Creatinine", "unit": "mg/dL", "kind": "number", "step": "any", "min": "0"},
    {"name": "serum_sodium", "label": "Serum Sodium", "unit": "mEq/L", "kind": "number", "step": "any", "min": "0"},
    {"name": "sex", "label": "Sex", "unit": "Select the dataset encoding", "kind": "select", "choices": [("0", "Female (0)"), ("1", "Male (1)")]},
    {"name": "smoking", "label": "Smoking", "unit": "Does the patient smoke?", "kind": "select", "choices": [("0", "No"), ("1", "Yes")]},
    {"name": "time", "label": "Follow-up Time", "unit": "days", "kind": "number", "step": "any", "min": "0"},
]

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "student-project-local-key")

# Load the user's existing trained model and fitted scaler.
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Basic compatibility checks help catch accidentally mismatched files.
if getattr(model, "n_features_in_", None) != len(FEATURES):
    raise ValueError("The uploaded SVC model does not match the 12 expected input features.")
if getattr(scaler, "n_features_in_", None) != len(FEATURES):
    raise ValueError("The uploaded scaler does not match the 12 expected input features.")
scaler_features = list(getattr(scaler, "feature_names_in_", FEATURES))
if scaler_features != FEATURES:
    raise ValueError("The scaler feature names/order do not match the application input order.")


def validate_form(form):
    values = {}
    errors = {}

    for field in FIELD_INFO:
        name = field["name"]
        raw_value = form.get(name, "").strip()

        if raw_value == "":
            errors[name] = "This field is required."
            continue

        try:
            number = float(raw_value)
        except ValueError:
            errors[name] = "Please enter a valid number or select an option."
            continue

        if not np.isfinite(number):
            errors[name] = "Please enter a finite number."
            continue

        if field["kind"] == "select" and number not in (0.0, 1.0):
            errors[name] = "Please select one of the available options."
            continue

        if field.get("min") is not None and number < float(field["min"]):
            errors[name] = f"Value must be at least {field['min']}."
            continue

        if field.get("max") is not None and number > float(field["max"]):
            errors[name] = f"Value must be no more than {field['max']}."
            continue

        values[name] = number

    return values, errors


def predict_survival(values):
    # Use the same column names and order used when fitting the saved scaler.
    input_frame = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    scaled_input = scaler.transform(input_frame)
    prediction = int(model.predict(scaled_input)[0])
    return prediction


@app.route("/", methods=["GET", "POST"])
def home():
    errors = {}
    result = None
    failure = None
    form_values = {}

    if request.method == "POST":
        form_values = request.form.to_dict()
        values, errors = validate_form(request.form)

        if not errors:
            try:
                result = predict_survival(values)
            except Exception:
                app.logger.exception("Prediction failed")
                failure = "Prediction could not be completed. Check that the model and scaler files are correct."

    return render_template(
        "index.html",
        fields=FIELD_INFO,
        errors=errors,
        result=result,
        failure=failure,
        form_values=form_values,
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": "SVC", "features": len(FEATURES)}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
