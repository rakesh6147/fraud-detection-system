from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("fraud_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""

    if request.method == "POST":
        amount = float(request.form["amount"])
        hour = int(request.form["hour"])
        count = int(request.form["count"])
        foreign = int(request.form["foreign"])

        features = np.array([[amount, hour, count, foreign]])
        features = scaler.transform(features)

        prediction = model.predict(features)

        if prediction[0] == 1:
            result = "⚠️ Fraudulent Transaction Detected"
        else:
            result = "✅ Legitimate Transaction"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
