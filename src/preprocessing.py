"""Data preprocessing: cleaning, encoding, scaling, and splitting."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

logger = logging.getLogger("stress_risk_ml")


@dataclass
class ProcessedData:
    """Container for train/test splits and fitted transformers."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    label_encoder: LabelEncoder
    preprocessor: ColumnTransformer


def build_preprocessor(
    numerical_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    """Build a sklearn ColumnTransformer for the feature matrix.

    Numerical features: impute with mean, then standard-scale.
    Categorical features: impute with most-frequent, then one-hot encode.

    Args:
        numerical_cols: List of numerical column names.
        categorical_cols: List of categorical column names.

    Returns:
        Unfitted ColumnTransformer.
    """
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", num_pipeline, numerical_cols),
        ("cat", cat_pipeline, categorical_cols),
    ])


def preprocess(
    df: pd.DataFrame,
    target_col: str = "stress_level",
    test_size: float = 0.20,
    seed: int = 42,
) -> ProcessedData:
    """Run the full preprocessing pipeline on the raw dataframe.

    Steps:
        1. Separate features and target.
        2. Identify numerical vs. categorical columns.
        3. Encode the target variable.
        4. Train/test split (stratified).
        5. Fit the column transformer on training data only.

    Args:
        df: Raw dataframe with features and target.
        target_col: Name of the target column.
        test_size: Fraction of data reserved for testing.
        seed: Random seed for the split.

    Returns:
        ProcessedData with arrays, feature names, and fitted transformers.
    """
    logger.info("Starting preprocessing pipeline")

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(str)

    numerical_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    logger.info(
        "Features: %d numerical, %d categorical", len(numerical_cols), len(categorical_cols)
    )

    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    logger.info("Target classes: %s", list(le.classes_))

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=seed, stratify=y_encoded
    )
    logger.info("Train size: %d, Test size: %d", len(X_train), len(X_test))

    # Fit preprocessor on training data only
    preprocessor = build_preprocessor(numerical_cols, categorical_cols)
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    # Collect transformed feature names
    feature_names = numerical_cols.copy()
    if categorical_cols:
        ohe = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        feature_names += list(ohe.get_feature_names_out(categorical_cols))

    return ProcessedData(
        X_train=X_train_transformed,
        X_test=X_test_transformed,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        label_encoder=le,
        preprocessor=preprocessor,
    )
