from flask import Flask, request, jsonify, render_template
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# -------------------------------
# Load Dataset
# -------------------------------
data = pd.read_csv("student_data.csv")

# Inputs and Output
X = data[['study_hours', 'attendance', 'sleep_hours']]
y = data['marks']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)


# -------------------------------
# HOME PAGE
# -------------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -------------------------------
# PERFORMANCE PAGE
# -------------------------------
@app.route("/performance")
def performance():
    return render_template("performance.html")


# -------------------------------
# AI PREDICTION API
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    study = float(data["study_hours"])
    attendance = float(data["attendance"])
    sleep = float(data["sleep_hours"])

    input_data = pd.DataFrame(
        [[study, attendance, sleep]],
        columns=['study_hours', 'attendance', 'sleep_hours']
    )

    prediction = model.predict(input_data)

    return jsonify({
        "marks": round(prediction[0], 2)
    })


# -------------------------------
# RUN SERVER
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)