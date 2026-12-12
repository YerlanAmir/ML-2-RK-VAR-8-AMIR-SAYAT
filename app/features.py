import numpy as np

FEATURES = ["clicks_total", "active_days", "clicks_per_day", "first_day",
            "share_forum", "share_quiz", "share_content", "share_resource", "share_nav",
            "n_submitted", "mean_score", "late_rate"]
MODEL_FEATURES = FEATURES + ["num_of_prev_attempts", "studied_credits"]
LOG_COLS = ["clicks_total", "clicks_per_day"]


def _matrix(df, cols):
    X = df[cols].astype(float).copy()
    X[LOG_COLS] = np.log1p(X[LOG_COLS].clip(lower=0))
    return X.values


def cluster_matrix(df):
    """Behaviour-only matrix used for clustering and generation (before scaling)."""
    return _matrix(df, FEATURES)


def model_matrix(df):
    """Matrix for the at-risk classifier. No sensitive attributes are used."""
    return _matrix(df, MODEL_FEATURES)
