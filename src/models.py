"""Model definitions and hyperparameter search spaces."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def get_models(seed: int = 42) -> dict:
    """Return a dictionary of model name -> unfitted estimator.

    All models are classical ML classifiers as required.

    Args:
        seed: Random seed for reproducible model initialization.

    Returns:
        Dict mapping model names to sklearn estimators.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, solver="lbfgs", random_state=seed
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, random_state=seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=15, random_state=seed, n_jobs=-1
        ),
        "Naive Bayes": GaussianNB(),
        "SVM": SVC(
            kernel="rbf", probability=True, random_state=seed
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5, n_jobs=-1
        ),
    }


def get_param_grids() -> dict[str, dict]:
    """Return hyperparameter search spaces for RandomizedSearchCV.

    Returns:
        Dict mapping model name -> param distribution dict.
    """
    return {
        "Logistic Regression": {
            "C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
            "l1_ratio": [0],  # equivalent to l2 penalty
            "solver": ["lbfgs", "saga"],
        },
        "Decision Tree": {
            "max_depth": [3, 5, 8, 10, 15, 20, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 5, 10],
            "criterion": ["gini", "entropy"],
        },
        "Random Forest": {
            "n_estimators": [50, 100, 200, 300],
            "max_depth": [5, 10, 15, 20, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", "log2"],
        },
        "Naive Bayes": {
            "var_smoothing": [1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6],
        },
        "SVM": {
            "C": [0.1, 0.5, 1.0, 5.0, 10.0],
            "kernel": ["rbf", "poly"],
            "gamma": ["scale", "auto", 0.01, 0.1],
        },
        "KNN": {
            "n_neighbors": [3, 5, 7, 9, 11, 15],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan", "minkowski"],
        },
    }
