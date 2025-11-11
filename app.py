# app.py
import os
import sqlite3
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image, ImageOps
import numpy as np
from tensorflow.keras.models import load_model

# ---------------- CONFIG ----------------
UPLOAD_FOLDER = "uploads"
DB_PATH = "database.db"
MODEL_PATH = "face_emotionModel.h5"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}

# Make sure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.secret_key = "dev_secret_key_for_flash"

# ---------------- MODEL + LABELS ----------------
EMOTION_LABELS = {
    0: "Angry", 1: "Disgust", 2: "Fear",
    3: "Happy", 4: "Sad", 5: "Surprise", 6: "Neutral"
}

FRIENDLY_MSG = {
    "Angry": "You appear angry. Take a deep breath — what’s bothering you?",
    "Disgust": "You look displeased. Is something making you uncomfortable?",
    "Fear": "You seem scared or worried. Everything okay?",
    "Happy": "You’re smiling — great to see you happy! What’s the good news?",
    "Sad": "You are frowning. Why are you sad?",
    "Surprise": "You look surprised! Did something unexpected happen?",
    "Neutral": "You look neutral. How are you feeling today?"
}

model = None
if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
    print(f"✅ Loaded model: {MODEL_PATH}")
else:
    print(f"⚠️ Model file '{MODEL_PATH}' not found — predictions disabled.")

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT,
            age INTEGER,
            image_path TEXT,
            predicted_emotion TEXT,
            created_at TEXT
        );
    ''')
    conn.commit()
    conn.close()

# ---------------- HELPERS ----------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image_for_model(image_path):
    img = Image.open(image_path).convert('L')
    img = ImageOps.fit(img, (48, 48), Image.BICUBIC)
    arr = np.array(img, dtype='float32') / 255.0
    arr = arr.reshape(1, 48, 48, 1)
    return arr

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    """Serve uploaded files"""
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

@app.route("/predict", methods=["POST"])
def predict():
    if 'photo' not in request.files:
        flash("No photo part in the form.")
        return redirect(url_for("index"))

    photo = request.files['photo']
    name = request.form.get('name', '').strip()
    email = request.form.get('email', '').strip()
    age = request.form.get('age', '').strip()

    if not photo or photo.filename == '':
        flash("No selected file.")
        return redirect(url_for("index"))

    if not allowed_file(photo.filename):
        flash("File type not allowed. Use png, jpg, jpeg, or gif.")
        return redirect(url_for("index"))

    filename = secure_filename(photo.filename)
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    unique_name = f"{timestamp}_{filename}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    photo.save(save_path)

    predicted_emotion = None
    message = "⚠️ Model not available. Please train the model first."
    if model:
        try:
            x = preprocess_image_for_model(save_path)
            preds = model.predict(x)
            idx = int(np.argmax(preds, axis=1)[0])
            predicted_emotion = EMOTION_LABELS.get(idx, "Unknown")
            message = FRIENDLY_MSG.get(predicted_emotion, f"I think you are {predicted_emotion}.")
        except Exception as e:
            message = f"Error during prediction: {e}"

    # Save record to DB
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO users (name, email, age, image_path, predicted_emotion, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (name, email, age if age else None, unique_name, predicted_emotion, datetime.utcnow().isoformat()))
    conn.commit()
    conn.close()

    # Show image + result
    image_url = url_for("uploaded_file", filename=unique_name)
    return render_template("index.html", result=message, predicted_emotion=predicted_emotion, image_url=image_url)

# ---------------- MAIN ----------------
if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5000)
