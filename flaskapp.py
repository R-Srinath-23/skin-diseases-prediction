# flask_app.py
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

app = Flask(__name__)
CORS(app, supports_credentials=True, resources={r"/*": {"origins": "*"}})

# ===== CONFIG =====
SECRET_KEY = "CHANGE_THIS_SECRET_TO_SOMETHING_RANDOM_!@#2025"
JWT_EXP_DELTA_HOURS = 24  # token validity

# ==============================
# 🔹 Database Connection
# ==============================
def get_db_connection():
    connection = mysql.connector.connect(
        host="localhost",
        user="root",
        password="Srinath@23",
        database="Skin_Disease_Prediction"
    )
    return connection

# ==============================
# 🔹 Helper: token_required decorator
# ==============================
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None

        # Token can come from Authorization header
        auth_header = request.headers.get('Authorization', None)
        if auth_header:
            parts = auth_header.split()
            if len(parts) == 2 and parts[0].lower() == 'bearer':
                token = parts[1]

        if not token:
            return jsonify({"error": "Token is missing!"}), 401

        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
            request.user = {
                "user_id": payload["user_id"],
                "user_name": payload.get("user_name")
            }
        except jwt.ExpiredSignatureError:
            return jsonify({"error": "Token expired. Please login again."}), 401
        except jwt.InvalidTokenError as e:
            return jsonify({"error": f"Invalid token: {str(e)}"}), 401
        except Exception as e:
            return jsonify({"error": f"Token decode error: {str(e)}"}), 401

        return f(*args, **kwargs)
    return decorated

# ==============================
# 🔹 SIGN UP API
# ==============================
@app.route('/api/signup', methods=['POST'])
def signup():
    data = request.get_json()
    name = data.get('name')
    email = data.get('email')
    password = data.get('password')

    if not (name and email and password):
        return jsonify({"error": "Name, email and password are required."}), 400

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute("SELECT * FROM Users WHERE email = %s", (email,))
    if cursor.fetchone():
        cursor.close()
        connection.close()
        return jsonify({"error": "Email already exists!"}), 400

    # Hash password before storing
    hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
    hashed_str = hashed.decode('utf-8')  # store as text

    cursor.execute("""
        INSERT INTO Users (user_name, email, password)
        VALUES (%s, %s, %s)
    """, (name, email, hashed_str))

    connection.commit()
    cursor.close()
    connection.close()

    return jsonify({"message": "User registered successfully!"}), 201

# ==============================
# 🔹 LOGIN API (returns JWT) — robust handling for old/plain DB values
# ==============================
@app.route('/api/login', methods=['POST'])
def login():
    data = request.get_json()
    email = data.get("email")
    password = data.get("password")

    if not (email and password):
        return jsonify({"error": "Email and password required."}), 400

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT user_id, user_name, password
        FROM Users
        WHERE email = %s
    """, (email,))

    user = cursor.fetchone()

    if not user:
        cursor.close()
        connection.close()
        return jsonify({"error": "Invalid email or password"}), 401

    stored_password = user.get("password")  # this should be a string from DB

    # Normalize to str and bytes safely
    if stored_password is None:
        cursor.close()
        connection.close()
        return jsonify({"error": "Invalid email or password"}), 401

    # Attempt bcrypt check if stored_password looks like a bcrypt hash
    password_matches = False
    tried_bcrypt = False

    try:
        # If stored_password already looks like a bcrypt hash (starts with $2)
        if isinstance(stored_password, str) and stored_password.startswith("$2"):
            tried_bcrypt = True
            stored_bytes = stored_password.encode('utf-8')
            if bcrypt.checkpw(password.encode('utf-8'), stored_bytes):
                password_matches = True
    except ValueError:
        # bcrypt raised value error (e.g. invalid salt) -> fallthrough to other checks
        tried_bcrypt = True
        password_matches = False
    except Exception:
        tried_bcrypt = True
        password_matches = False

    # If bcrypt check not done or failed, try a plain-text comparison (legacy support).
    # If plain match succeeds, re-hash and update DB to store secure bcrypt hash.
    if not password_matches:
        # plain text compare (legacy)
        try:
            if password == stored_password:
                password_matches = True

                # Re-hash this plain password and update DB so next time bcrypt will work
                new_hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
                try:
                    update_cursor = connection.cursor()
                    update_cursor.execute("UPDATE Users SET password = %s WHERE user_id = %s", (new_hashed, user["user_id"]))
                    connection.commit()
                    update_cursor.close()
                except Exception:
                    # don't fail login if update fails; log would be ideal in production
                    pass
        except Exception:
            password_matches = False

    cursor.close()
    connection.close()

    if not password_matches:
        return jsonify({"error": "Invalid email or password"}), 401

    # Create JWT token
    payload = {
        "user_id": user["user_id"],
        "user_name": user["user_name"],
        "exp": datetime.utcnow() + timedelta(hours=JWT_EXP_DELTA_HOURS)
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm="HS256")

    return jsonify({
        "message": "Login successful!",
        "token": token,
        "user_id": user["user_id"],
        "user_name": user["user_name"]
    }), 200

# ==============================
# 🔹 PREDICT API (Protected)
# ==============================
@app.route("/predict", methods=["POST"])
@token_required
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        # Read file bytes
        img_bytes = file.read()

        # Convert to PIL Image for prediction
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # ML model prediction (you already have this function)
        label, confidence = predict_image(image)

        # Save prediction to DB (use user_id from token)
        user_id = request.user["user_id"]

        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO Predictions (user_id, image, skin_disease_name, prediction_date)
            VALUES (%s, %s, %s, NOW())
        """, (user_id, img_bytes, label))

        connection.commit()
        cursor.close()
        connection.close()

        return jsonify({
            "prediction": label,
            "confidence": f"{confidence:.2f}%"
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ==============================
# 🔹 HISTORY API (Protected)
# ==============================
@app.route("/api/history", methods=["GET"])
@token_required
def get_history():
    user_id = request.user["user_id"]

    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)

    cursor.execute("""
        SELECT prediction_id, skin_disease_name, image, prediction_date
        FROM Predictions
        WHERE user_id = %s
        ORDER BY prediction_date DESC
    """, (user_id,))

    records = cursor.fetchall()

    cursor.close()
    connection.close()

    grouped_history = {}

    for record in records:
        # Ensure prediction_date is datetime (it should be if column is DATETIME)
        date_str = record["prediction_date"].strftime("%Y-%m-%d")

        # Convert image bytes to Base64 string
        img_base64 = base64.b64encode(record["image"]).decode("utf-8")

        grouped_history.setdefault(date_str, []).append({
            "prediction_id": record["prediction_id"],
            "skin_disease_name": record["skin_disease_name"],
            "image_base64": img_base64,
            "prediction_date": record["prediction_date"].isoformat()
        })

    return jsonify(grouped_history), 200

# ==============================
# 🔹 Run App
# ==============================
if __name__ == "__main__":
    print("✅ Flask server running on http://127.0.0.1:5000")
    app.run(debug=True)
