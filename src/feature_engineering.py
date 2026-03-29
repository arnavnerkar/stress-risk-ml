"""Feature engineering: derived features, interactions, and selection."""

import logging

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif

logger = logging.getLogger("stress_risk_ml")


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features from existing columns.

    Automatically detects whether the dataset is the real (Student Stress
    Factors) or synthetic dataset and engineers appropriate features.

    Args:
        df: DataFrame with raw features.

    Returns:
        DataFrame with new columns appended.
    """
    df = df.copy()

    # ── Real dataset features (Student Stress Factors) ───────────────────
    if "anxiety_level" in df.columns:
        # Psychological distress composite
        if "depression" in df.columns and "anxiety_level" in df.columns:
            df["psych_distress"] = (
                df["anxiety_level"] + df["depression"]
            )

        # Self-esteem to anxiety ratio (resilience indicator)
        if "self_esteem" in df.columns and "anxiety_level" in df.columns:
            safe_anxiety = df["anxiety_level"].replace(0, 0.1)
            df["esteem_anxiety_ratio"] = (
                df["self_esteem"] / safe_anxiety
            ).round(2)

        # Academic pressure composite
        if "study_load" in df.columns and "academic_performance" in df.columns:
            df["academic_pressure"] = (
                df["study_load"] - df["academic_performance"]
            )

        # Social vulnerability (low support + high peer pressure + bullying)
        if all(c in df.columns for c in ["social_support", "peer_pressure", "bullying"]):
            df["social_vulnerability"] = (
                df["peer_pressure"] + df["bullying"] - df["social_support"]
            )

        # Environment quality composite
        if all(c in df.columns for c in ["noise_level", "living_conditions", "safety"]):
            df["env_quality"] = (
                df["living_conditions"] + df["safety"] - df["noise_level"]
            )

        # Physical health composite
        if all(c in df.columns for c in ["headache", "blood_pressure", "breathing_problem"]):
            df["physical_symptoms"] = (
                df["headache"] + df["blood_pressure"] + df["breathing_problem"]
            )

    # ── Synthetic dataset features ───────────────────────────────────────
    if "sleep_duration" in df.columns:
        df["sleep_deficit"] = (8.0 - df["sleep_duration"]).clip(lower=0)
        df["is_sleep_deprived"] = (df["sleep_duration"] < 5).astype(float)

    if "screen_time" in df.columns and "sleep_duration" in df.columns:
        safe_sleep = df["sleep_duration"].replace(0, 0.1)
        df["screen_sleep_ratio"] = (df["screen_time"] / safe_sleep).round(2)

    if "exercise_frequency" in df.columns and "social_interaction" in df.columns:
        df["activity_score"] = np.log1p(
            df["exercise_frequency"] + df["social_interaction"]
        ).round(2)

    if "mental_fatigue_score" in df.columns and "mood_score" in df.columns:
        df["fatigue_mood_gap"] = (
            df["mental_fatigue_score"] - df["mood_score"]
        ).round(2)

    if "workload" in df.columns and "sleep_duration" in df.columns:
        df["workload_sleep_interaction"] = (
            (df["workload"] / 10) * (8.0 - df["sleep_duration"]).clip(lower=0)
        ).round(2)

    new_cols = len(df.columns)
    logger.info("Added derived features; total columns: %d", new_cols)
    return df


def select_top_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    k: int = 15,
) -> tuple[list[str], np.ndarray]:
    """Identify the top-k features using ANOVA F-test.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        feature_names: Names corresponding to columns of X_train.
        k: Number of top features to select.

    Returns:
        Tuple of (selected feature names, boolean mask for column selection).
    """
    k = min(k, X_train.shape[1])
    selector = SelectKBest(f_classif, k=k)
    selector.fit(X_train, y_train)
    mask = selector.get_support()
    selected = [name for name, keep in zip(feature_names, mask) if keep]
    logger.info("Selected top %d features: %s", k, selected)
    return selected, mask
