# 🩺 Skin Disease Prediction

A Full Stack Web Application that predicts skin diseases from uploaded images using a Deep Learning model built with PyTorch.

## 🚀 Tech Stack

Frontend: React + Tailwind CSS  
Backend: Flask (Python)  
Database: MySQL  
Deep Learning: PyTorch  
API Type: REST API  

---

# 📌 Features

- User Registration & Login
- Image Upload for Skin Disease Detection
- AI-Based Prediction with Confidence Score
- MySQL Database Integration
- REST API Architecture
- Modern UI using Tailwind CSS

---

# ⚙️ Backend Installation

Install required Python packages inside the project folder:

```bash
pip install flask flask-cors torch torchvision pillow numpy mysql-connector-python
```

---

# 🗄️ MySQL Installation & Setup

## Step 1: Install MySQL

Download MySQL:  
https://dev.mysql.com/downloads/mysql/

During installation:
- Choose Developer Default
- Set root password
- Remember username & password

---

## Step 2: Create Database

Open MySQL Command Line and run:

```sql
CREATE DATABASE skin_disease_db;
USE skin_disease_db;
```

---

## Step 3: Create Tables

### User Table

```sql
CREATE TABLE user (
    id INT PRIMARY KEY AUTO_INCREMENT,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(150) UNIQUE NOT NULL,
    password VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### Prediction Table

```sql
CREATE TABLE prediction (
    id INT PRIMARY KEY AUTO_INCREMENT,
    user_id INT NOT NULL,
    image_path VARCHAR(255) NOT NULL,
    predicted_class VARCHAR(100) NOT NULL,
    confidence FLOAT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES user(id) ON DELETE CASCADE
);
```

---

## 🔐 Update Database Configuration

In `flask_app.py`, update your database credentials:

```python
connection = mysql.connector.connect(
    host="localhost",
    user="your_username",
    password="your_password",
    database="skin_disease_db"
)
```

⚠️ Important: Do NOT push real passwords to GitHub.

---

# ▶️ Run Flask Application

```bash
python flaskapp.py
```

Backend will run at:

http://127.0.0.1:5000

---

# 🌐 Frontend Setup (React + Tailwind)

## Step 1: Navigate to Frontend Folder

```bash
cd Frontend_Skin_Prediction
npm install
```

---

# 🎨 Install Tailwind CSS

## Step 1: Install Dependencies

```bash
npm install -D tailwindcss postcss autoprefixer
```

## Step 2: Initialize Tailwind

```bash
npx tailwindcss init -p
```

## Step 3: Configure tailwind.config.js

```javascript
/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./src/**/*.{js,jsx,ts,tsx}",
  ],
  theme: {
    extend: {},
  },
  plugins: [],
}
```

## Step 4: Update src/index.css

Replace everything with:

```css
@tailwind base;
@tailwind components;
@tailwind utilities;
```

## Step 5: Start React Application

```bash
npm start
```

Frontend runs at:

http://localhost:3000

---

# 🧠 How It Works

1. User uploads a skin image.
2. Image is sent to Flask backend.
3. PyTorch model processes the image.
4. Prediction + confidence score is generated.
5. Result is stored in MySQL.
6. Response is displayed in React UI.

---