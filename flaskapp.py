from flask import Flask, request, jsonify
from flask_cors import CORS
import mysql.connector
from datetime import datetime, timedelta
from Skin_Prediction.prediction import predict_image
from PIL import Image
import base64
import io
import jwt
import bcrypt
from functools import wraps
import secrets
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

app = Flask(__name__)
CORS(app)

# ==============================
# 🔹 CONFIG
# ==============================
SECRET_KEY = "CHANGE_THIS_TO_RANDOM_SECRET"
JWT_EXP_DELTA_HOURS = 24
RESET_TOKEN_EXP_MINUTES = 15

EMAIL_ADDRESS = "srin2383@gmail.com"
EMAIL_PASSWORD = "jjpjerxxdspawezf"
FRONTEND_URL = "http://localhost:3000"

# ==============================
# 🔹 Database Connection
# ==============================
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="Srinath@23",
        database="Skin_Disease_Prediction"
    )

# ==============================
# 🔹 Email Function
# ==============================
def send_reset_email(to_email, reset_token):
    reset_link = f"{FRONTEND_URL}/reset-password/{reset_token}"

    subject = "Password Reset Request"
    body = f"""
Hello,

Click below to reset your password:

{reset_link}

Link expires in 15 minutes.
"""

    message = MIMEMultipart()
    message["From"] = EMAIL_ADDRESS
    message["To"] = to_email
    message["Subject"] = subject
    message.attach(MIMEText(body, "plain"))

    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()
    server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
    server.send_message(message)
    server.quit()

# ==============================
# 🔹 JWT Decorator
# ==============================
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get("Authorization")

        if not auth_header or not auth_header.startswith("Bearer "):
            return jsonify({"error": "Token missing"}), 401

        token = auth_header.split(" ")[1]

        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
            request.user = payload
        except jwt.ExpiredSignatureError:
            return jsonify({"error": "Token expired"}), 401
        except jwt.InvalidTokenError:
            return jsonify({"error": "Invalid token"}), 401

        return f(*args, **kwargs)

    return decorated

# ==============================
# 🔹 SIGNUP (Multiple Users)
# ==============================
@app.route("/api/signup", methods=["POST"])
def signup():
    data = request.get_json()

    name = data.get("name")
    email = data.get("email")
    password = data.get("password")

    if not name or not email or not password:
        return jsonify({"error": "All fields required"}), 400

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("SELECT * FROM Users WHERE email=%s", (email,))
    if cursor.fetchone():
        return jsonify({"error": "Email already registered"}), 400

    hashed_password = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

    cursor.execute("""
        INSERT INTO Users (user_name, email, password)
        VALUES (%s, %s, %s)
    """, (name, email, hashed_password))

    conn.commit()
    cursor.close()
    conn.close()

    return jsonify({"message": "User registered successfully"}), 201

# ==============================
# 🔹 LOGIN
# ==============================
@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json()
    email = data.get("email")
    password = data.get("password")

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("SELECT * FROM Users WHERE email=%s", (email,))
    user = cursor.fetchone()

    if not user:
        return jsonify({"error": "Invalid email or password"}), 401

    if not bcrypt.checkpw(password.encode(), user["password"].encode()):
        return jsonify({"error": "Invalid email or password"}), 401

    payload = {
        "user_id": user["user_id"],
        "user_name": user["user_name"],
        "exp": datetime.utcnow() + timedelta(hours=JWT_EXP_DELTA_HOURS)
    }

    token = jwt.encode(payload, SECRET_KEY, algorithm="HS256")

    cursor.close()
    conn.close()

    return jsonify({
        "token": token,
        "user_name": user["user_name"]
    })

# ==============================
# 🔹 FORGOT PASSWORD
# ==============================
@app.route("/api/forgot-password", methods=["POST"])
def forgot_password():
    data = request.get_json()
    email = data.get("email")

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("SELECT user_id FROM Users WHERE email=%s", (email,))
    user = cursor.fetchone()

    if user:
        reset_token = secrets.token_urlsafe(32)
        expiry = datetime.utcnow() + timedelta(minutes=RESET_TOKEN_EXP_MINUTES)

        cursor.execute("""
            UPDATE Users
            SET reset_token=%s, reset_token_expiry=%s
            WHERE email=%s
        """, (reset_token, expiry, email))

        conn.commit()

        send_reset_email(email, reset_token)

    cursor.close()
    conn.close()

    return jsonify({
        "message": "If email exists, reset link sent."
    })

# ==============================
# 🔹 RESET PASSWORD
# ==============================
@app.route("/api/reset-password", methods=["POST"])
def reset_password():
    data = request.get_json()
    token = data.get("token")
    new_password = data.get("password")

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("SELECT * FROM Users WHERE reset_token=%s", (token,))
    user = cursor.fetchone()

    if not user:
        return jsonify({"error": "Invalid or expired token"}), 400

    if datetime.utcnow() > user["reset_token_expiry"]:
        return jsonify({"error": "Token expired"}), 400

    hashed_password = bcrypt.hashpw(new_password.encode(), bcrypt.gensalt()).decode()

    cursor.execute("""
        UPDATE Users
        SET password=%s,
            reset_token=NULL,
            reset_token_expiry=NULL
        WHERE user_id=%s
    """, (hashed_password, user["user_id"]))

    conn.commit()
    cursor.close()
    conn.close()

    return jsonify({"message": "Password reset successful"})

# ==============================
# 🔹 PREDICT (USER-SPECIFIC)
# ==============================
@app.route("/predict", methods=["POST"])
@token_required
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Image required"}), 400

    file = request.files["image"]
    img_bytes = file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    label, confidence = predict_image(image)

    user_id = request.user["user_id"]

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO Predictions (user_id, image, skin_disease_name, prediction_date)
        VALUES (%s, %s, %s, NOW())
    """, (user_id, img_bytes, label))

    conn.commit()
    cursor.close()
    conn.close()

    return jsonify({
        "prediction": label,
        "confidence": f"{confidence:.2f}%"
    })

# ==============================
# 🔹 USER HISTORY
# ==============================
@app.route("/api/history", methods=["GET"])
@token_required
def history():

    user_id = request.user["user_id"]

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT prediction_id, skin_disease_name, image, prediction_date
        FROM Predictions
        WHERE user_id = %s
        ORDER BY prediction_date DESC
    """, (user_id,))

    records = cursor.fetchall()

    history = {}

    for r in records:

        date = r["prediction_date"].strftime("%Y-%m-%d")

        if date not in history:
            history[date] = []

        history[date].append({
            "prediction_id": r["prediction_id"],
            "skin_disease_name": r["skin_disease_name"],
            "image_base64": base64.b64encode(r["image"]).decode("utf-8"),
            "prediction_date": r["prediction_date"].isoformat()
        })

    cursor.close()
    conn.close()

    return jsonify(history)

# ==============================
# 🔹 RUN
# ==============================
if __name__ == "__main__":
    print("✅ Multi-User Flask Backend Running...")
    app.run(debug=True)
