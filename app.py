from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

model = joblib.load("stroke_model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    data = {
        "gender": request.form['gender'],
        "age": float(request.form['age']),
        "hypertension": int(request.form['hypertension']),
        "heart_disease": int(request.form['heart_disease']),
        "ever_married": request.form['ever_married'],
        "work_type": request.form['work_type'],
        "Residence_type": request.form['Residence_type'],
        "avg_glucose_level": float(request.form['avg_glucose_level']),
        "bmi": float(request.form['bmi']),
        "smoking_status": request.form['smoking_status']
    }

    df = pd.DataFrame([data])

    prediction = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    probability = round(prob * 100,2)

    if prob >= 0.7:
        level = "High Risk"
    elif prob >= 0.4:
        level = "Moderate Risk"
    else:
        level = "Low Risk"

    result = "High Risk of Stroke" if prediction == 1 else "Low Risk of Stroke"

    return render_template(
        "index.html",
        prediction=result,
        probability=probability,
        risk_level=level,
        user_input=data
    )

if __name__ == "__main__":
    app.run(debug=True)