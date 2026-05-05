"""
EduPredictorX - Student Performance Analysis System
Main Flask application.

Routes:
    /            -> Home page
    /register    -> Register new account
    /login       -> Log in
    /logout      -> Log out
    /dashboard   -> User dashboard (login required)
    /predict     -> Student input form (login required)
    /predict     -> POST handler that runs the ML model
    /result      -> Prediction result page (rendered after POST)
"""

import os
import pickle
import sqlite3
from functools import wraps

import numpy as np
import pandas as pd
from flask import (
    Flask,
    flash,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "users.db")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-change-me")


# ---------------------------------------------------------------------------
# Database helpers (SQLite)
# ---------------------------------------------------------------------------

def get_db() -> sqlite3.Connection:
    """Return a per-request SQLite connection."""
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    """Create the users table if it doesn't already exist."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT UNIQUE NOT NULL,
            email         TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Machine learning model loading
# ---------------------------------------------------------------------------

def load_model():
    """Load the trained regression model from model.pkl."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"model.pkl not found at {MODEL_PATH}. "
            "Run `python flask_app/train_model.py` first."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


# Loaded once at startup
MODEL = None


def get_model():
    global MODEL
    if MODEL is None:
        MODEL = load_model()
    return MODEL


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

def login_required(view):
    """Decorator that redirects to /login when no user is in session."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.context_processor
def inject_user():
    """Make the current user available in every template."""
    return {"current_user": session.get("username")}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm") or ""

        # Basic validation
        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("register.html")
        if password != confirm:
            flash("Passwords do not match.", "danger")
            return render_template("register.html")
        if len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return render_template("register.html")

        db = get_db()
        try:
            db.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
                (username, email, generate_password_hash(password)),
            )
            db.commit()
        except sqlite3.IntegrityError:
            flash("That username or email is already registered.", "danger")
            return render_template("register.html")

        flash("Account created. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        db = get_db()
        user = db.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?",
            (username, username.lower()),
        ).fetchone()

        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Invalid credentials. Please try again.", "danger")
            return render_template("login.html")

        session.clear()
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        flash(f"Welcome back, {user['username']}!", "success")
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))


@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html")


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    if request.method == "GET":
        return render_template("predict.html")

    # POST -> run the model
    try:
        gender = request.form["gender"]
        race_ethnicity = request.form["race_ethnicity"]
        parental_level_of_education = request.form["parental_level_of_education"]
        lunch = request.form["lunch"]
        test_preparation_course = request.form["test_preparation_course"]
        reading_score = float(request.form["reading_score"])
        writing_score = float(request.form["writing_score"])
    except (KeyError, ValueError):
        flash("Please fill in every field with valid values.", "danger")
        return redirect(url_for("predict"))

    if not (0 <= reading_score <= 100 and 0 <= writing_score <= 100):
        flash("Scores must be between 0 and 100.", "danger")
        return redirect(url_for("predict"))

    # Assemble single-row dataframe in the exact column order used at training
    input_df = pd.DataFrame([{
        "gender": gender,
        "race_ethnicity": race_ethnicity,
        "parental_level_of_education": parental_level_of_education,
        "lunch": lunch,
        "test_preparation_course": test_preparation_course,
        "reading_score": reading_score,
        "writing_score": writing_score,
    }])

    model = get_model()
    raw_prediction = float(model.predict(input_df)[0])
    predicted_math = float(np.clip(raw_prediction, 0, 100))

    # Average across the three subjects for the summary card
    overall_avg = round((predicted_math + reading_score + writing_score) / 3, 2)

    return render_template(
        "result.html",
        prediction=round(predicted_math, 2),
        overall_avg=overall_avg,
        details={
            "Gender": gender.title(),
            "Race / Ethnicity": race_ethnicity,
            "Parental Education": parental_level_of_education.title(),
            "Lunch": lunch.title(),
            "Test Preparation": test_preparation_course.title(),
            "Reading Score": int(reading_score),
            "Writing Score": int(writing_score),
        },
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    init_db()
    # Verify model loads at startup; fail fast with a clear message
    get_model()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
else:
    # Initialize DB even when imported by gunicorn / other WSGI servers
    init_db()
