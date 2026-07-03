from flask import Flask, render_template, request
import os

from resume_parser import extract_text
from screening import predict_resume

app = Flask(__name__)

UPLOAD_FOLDER = "resumes"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)   # Create folder if it doesn't exist

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["resume"]

    path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(path)

    text = extract_text(path)
    result = predict_resume(text)

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)