"""
EduPredictorX - Model Training Script
Trains a Linear Regression model to predict math scores
based on demographic factors and reading/writing scores.

Run this script once to generate model.pkl:
    python flask_app/train_model.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error


# Categorical and numerical fields used by the model
CATEGORICAL_FEATURES = [
    "gender",
    "race_ethnicity",
    "parental_level_of_education",
    "lunch",
    "test_preparation_course",
]
NUMERICAL_FEATURES = ["reading_score", "writing_score"]
TARGET = "math_score"


def build_synthetic_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Build a realistic synthetic dataset that mimics the popular
    StudentsPerformance dataset. We do this so the project is
    fully self-contained (no external CSV downloads required).
    """
    rng = np.random.default_rng(seed)

    genders = ["male", "female"]
    races = ["group A", "group B", "group C", "group D", "group E"]
    parental_edu = [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree",
    ]
    lunches = ["standard", "free/reduced"]
    prep = ["none", "completed"]

    # Sample categorical features
    gender = rng.choice(genders, n_samples)
    race = rng.choice(races, n_samples, p=[0.10, 0.20, 0.30, 0.25, 0.15])
    pedu = rng.choice(parental_edu, n_samples,
                      p=[0.10, 0.25, 0.25, 0.20, 0.15, 0.05])
    lunch = rng.choice(lunches, n_samples, p=[0.65, 0.35])
    prep_course = rng.choice(prep, n_samples, p=[0.65, 0.35])

    # Build a base ability score, then derive reading/writing/math from it
    base = rng.normal(loc=68, scale=14, size=n_samples)

    # Effects: parental education boosts ability
    pedu_effect = np.array([
        {"some high school": -6, "high school": -3, "some college": 0,
         "associate's degree": 2, "bachelor's degree": 5,
         "master's degree": 7}[p] for p in pedu
    ])
    lunch_effect = np.where(lunch == "standard", 3.0, -3.0)
    prep_effect = np.where(prep_course == "completed", 5.0, -1.0)
    gender_math_bias = np.where(gender == "male", 2.0, -2.0)

    ability = base + pedu_effect + lunch_effect + prep_effect

    reading_score = np.clip(
        ability + rng.normal(0, 5, n_samples) + np.where(gender == "female", 3, -3),
        0, 100,
    )
    writing_score = np.clip(
        ability + rng.normal(0, 5, n_samples) + np.where(gender == "female", 4, -4),
        0, 100,
    )
    math_score = np.clip(
        ability + rng.normal(0, 5, n_samples) + gender_math_bias,
        0, 100,
    )

    df = pd.DataFrame({
        "gender": gender,
        "race_ethnicity": race,
        "parental_level_of_education": pedu,
        "lunch": lunch,
        "test_preparation_course": prep_course,
        "reading_score": reading_score.round().astype(int),
        "writing_score": writing_score.round().astype(int),
        "math_score": math_score.round().astype(int),
    })
    return df


def build_pipeline() -> Pipeline:
    """Compose preprocessing + linear regression into a single pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERICAL_FEATURES),
        ]
    )
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ])
    return pipeline


def main() -> None:
    print("[train] Building dataset...")
    df = build_synthetic_dataset(n_samples=2000)
    print(f"[train] Dataset shape: {df.shape}")

    X = df[CATEGORICAL_FEATURES + NUMERICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("[train] Training Linear Regression model...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    print(f"[train] R^2 score : {r2:.4f}")
    print(f"[train] MAE       : {mae:.4f}")

    out_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"[train] Saved model to {out_path}")


if __name__ == "__main__":
    main()
