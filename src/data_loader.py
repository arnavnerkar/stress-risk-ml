"""Data loading and synthetic data generation."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("stress_risk_ml")

# Real dataset columns (Student Stress Factors — Kaggle/rxnach)
REAL_FEATURE_COLUMNS = [
    "anxiety_level",
    "self_esteem",
    "mental_health_history",
    "depression",
    "headache",
    "blood_pressure",
    "sleep_quality",
    "breathing_problem",
    "noise_level",
    "living_conditions",
    "safety",
    "basic_needs",
    "academic_performance",
    "study_load",
    "teacher_student_relationship",
    "future_career_concerns",
    "social_support",
    "peer_pressure",
    "extracurricular_activities",
    "bullying",
]

# Synthetic dataset columns
SYNTHETIC_FEATURE_COLUMNS = [
    "sleep_duration",
    "screen_time",
    "workload",
    "social_interaction",
    "exercise_frequency",
    "caffeine_intake",
    "mental_fatigue_score",
    "mood_score",
    "age",
    "gender",
    "occupation",
]

TARGET_COLUMN = "stress_level"

# Map numeric stress levels to labels for the real dataset
STRESS_LABEL_MAP = {0: "Low", 1: "Medium", 2: "High"}


def generate_synthetic_dataset(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic psychosocial stress dataset.

    Uses non-linear relationships, interaction effects, and threshold
    dynamics to create a decision boundary that cannot be trivially
    reverse-engineered by a linear model.

    Args:
        n_samples: Number of rows to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with features and a categorical stress_level target.
    """
    rng = np.random.default_rng(seed)
    logger.info("Generating synthetic dataset with %d samples", n_samples)

    # ── Base lifestyle features ──────────────────────────────────────────
    sleep_duration = rng.normal(6.5, 1.5, n_samples).clip(3, 10)
    screen_time = rng.normal(6, 2.5, n_samples).clip(0.5, 14)
    workload = rng.integers(1, 11, n_samples).astype(float)
    social_interaction = rng.exponential(5, n_samples).clip(0, 30)
    exercise_frequency = rng.integers(0, 8, n_samples).astype(float)
    caffeine_intake = rng.poisson(2, n_samples).clip(0, 8).astype(float)

    mental_fatigue_score = (
        0.3 * (10 - sleep_duration)
        + 0.2 * screen_time
        + 0.3 * workload
        - 0.1 * exercise_frequency
        + rng.normal(0, 1.0, n_samples)
    ).clip(0, 10)

    mood_score = (
        0.3 * sleep_duration
        + 0.15 * social_interaction
        + 0.2 * exercise_frequency
        - 0.2 * workload
        - 0.1 * screen_time
        + rng.normal(0, 1.2, n_samples)
    ).clip(1, 10)

    age = rng.integers(18, 65, n_samples).astype(float)
    gender = rng.choice(
        ["Male", "Female", "Non-binary"], n_samples, p=[0.45, 0.45, 0.10]
    )
    occupation = rng.choice(
        ["Student", "Professional", "Healthcare", "Manual Labor", "Retired"],
        n_samples,
        p=[0.25, 0.35, 0.15, 0.15, 0.10],
    )

    # ── Non-linear stress score ──────────────────────────────────────────
    sleep_penalty = np.where(
        sleep_duration < 5,
        2.0 * np.exp(5 - sleep_duration) / np.e,
        0.5 * (8 - sleep_duration).clip(0, None),
    )
    screen_effect = np.log1p(screen_time) * 0.8
    workload_sleep_interaction = (workload / 10) * ((8 - sleep_duration).clip(0, None) / 5)
    exercise_benefit = np.log1p(exercise_frequency) * 1.5
    isolation_penalty = np.where(social_interaction < 2, 1.5 * (2 - social_interaction), 0.0)
    age_factor = np.exp(-0.5 * ((age - 40) / 12) ** 2) * 0.8

    occ_risk = np.zeros(n_samples)
    occ_risk[occupation == "Healthcare"] = 0.7
    occ_risk[occupation == "Manual Labor"] = 0.4
    occ_risk[occupation == "Professional"] = 0.3
    occ_risk[occupation == "Student"] = 0.5
    occ_risk[occupation == "Retired"] = -0.3

    stress_score = (
        sleep_penalty + screen_effect + 0.25 * workload
        + 1.2 * workload_sleep_interaction - exercise_benefit
        + isolation_penalty + 0.20 * mental_fatigue_score
        - 0.15 * mood_score + 0.10 * caffeine_intake
        + age_factor + occ_risk + rng.normal(0, 0.6, n_samples)
    )

    terciles = np.percentile(stress_score, [33, 66])
    stress_level = np.where(
        stress_score < terciles[0], "Low",
        np.where(stress_score < terciles[1], "Medium", "High"),
    )

    df = pd.DataFrame({
        "sleep_duration": np.round(sleep_duration, 1),
        "screen_time": np.round(screen_time, 1),
        "workload": workload,
        "social_interaction": np.round(social_interaction, 1),
        "exercise_frequency": exercise_frequency,
        "caffeine_intake": caffeine_intake,
        "mental_fatigue_score": np.round(mental_fatigue_score, 1),
        "mood_score": np.round(mood_score, 1),
        "age": age,
        "gender": gender,
        "occupation": occupation,
        "stress_level": stress_level,
    })

    mask = rng.random(df.shape) < 0.03
    mask[:, -1] = False
    df = df.mask(mask)
    return df


def load_dataset(
    path: Path | None = None, n_samples: int = 1500, seed: int = 42
) -> pd.DataFrame:
    """Load dataset from CSV or generate synthetic data if the file doesn't exist.

    For the real dataset, maps numeric stress levels (0, 1, 2) to
    categorical labels (Low, Medium, High) for consistency.

    Args:
        path: Path to an existing CSV. If None or missing, synthetic data is generated
              and saved to data/dataset.csv.
        n_samples: Number of samples for synthetic generation.
        seed: Random seed.

    Returns:
        Loaded or generated DataFrame.
    """
    if path is not None and path.exists():
        logger.info("Loading dataset from %s", path)
        df = pd.read_csv(path)

        # Map numeric stress levels to categorical labels if needed
        if TARGET_COLUMN in df.columns and df[TARGET_COLUMN].dtype in ("int64", "float64"):
            df[TARGET_COLUMN] = df[TARGET_COLUMN].map(STRESS_LABEL_MAP)
            logger.info("Mapped numeric stress levels to: %s", STRESS_LABEL_MAP)

        return df

    df = generate_synthetic_dataset(n_samples=n_samples, seed=seed)

    from .utils import get_project_root

    out_path = get_project_root() / "data" / "dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved synthetic dataset to %s", out_path)
    return df
