from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_rf.pkl"

app = Flask(__name__)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "model_rf.pkl nahi mili. Is file ko app.py ke same folder mein rakhein."
    )

model = joblib.load(MODEL_PATH)

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        passenger = {
            "Pclass": int(request.form["Pclass"]),
            "Sex": int(request.form["Sex"]),
            "Age": float(request.form["Age"]),
            "SibSp": int(request.form["SibSp"]),
            "Parch": int(request.form["Parch"]),
            "Fare": float(request.form["Fare"]),
            "Embarked": int(request.form["Embarked"]),
        }

        if passenger["Pclass"] not in [1, 2, 3]:
            raise ValueError("Passenger class 1, 2, ya 3 honi chahiye.")
        if passenger["Sex"] not in [0, 1]:
            raise ValueError("Sex ki value invalid hai.")
        if passenger["Age"] < 0 or passenger["Fare"] < 0:
            raise ValueError("Age aur Fare negative nahi ho sakte.")
        if passenger["SibSp"] < 0 or passenger["Parch"] < 0:
            raise ValueError("Family counts negative nahi ho sakte.")
        if passenger["Embarked"] not in [0, 1, 2]:
            raise ValueError("Embarked ki value invalid hai.")

        input_df = pd.DataFrame([passenger], columns=FEATURES)
        prediction = int(model.predict(input_df)[0])

        result = (
            "Passenger is predicted to have survived."
            if prediction == 1
            else "Passenger is predicted not to have survived."
        )
        return render_template("index.html", prediction=result, submitted=passenger)

    except (ValueError, TypeError, KeyError) as error:
        return render_template(
            "index.html",
            error=f"Please enter valid values. Details: {error}"
        )


if __name__ == "__main__":
    app.run(debug=True)
