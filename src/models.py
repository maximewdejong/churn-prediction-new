"""Model definitions, threshold tuning and scoring for the churn models (notebook 03)."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import ANONYMOUS_TEST_ID, COUNT_COLUMNS, FEATURE_COLUMNS

SEED = 42
THRESHOLDS = np.arange(0.01, 1.0, 0.01)
LOGISTIC_C = [0.01, 0.1, 1.0]
TREE_DEPTHS = [3, 4, 5]
TREE_MIN_LEAF = 200
FOREST_DEPTHS = [6, 10]
FOREST_MIN_LEAF = [20, 50]
FOREST_TREES = 300
BOOST_ROUNDS = [100, 300]
BOOST_LEAVES = [15, 31]
BOOST_LEARNING_RATE = 0.05


def split_fold(features, train_cutoffs, check_cutoff):
    """Return (train rows, check rows) for one time-based fold."""
    train_cutoffs = pd.to_datetime(train_cutoffs)
    train = features[features["cutoff"].isin(train_cutoffs)]
    check = features[features["cutoff"] == pd.Timestamp(check_cutoff)]
    return train, check


def make_logistic(c_value):
    """Logistic regression: log1p on skewed counts, then standardise, then fit."""
    other_columns = [c for c in FEATURE_COLUMNS if c not in COUNT_COLUMNS]
    log_counts = ColumnTransformer([
        # one-to-one keeps the column names, so we can label the coefficients later.
        ("log_counts", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), COUNT_COLUMNS),
        ("other", "passthrough", other_columns),
    ])
    return Pipeline([
        ("log", log_counts),
        ("scale", StandardScaler()),  # puts coefficients on one comparable scale
        ("model", LogisticRegression(C=c_value, class_weight="balanced", max_iter=2000)),
    ])


def make_tree(depth):
    """Shallow decision tree; big leaves so every rule covers many users."""
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=TREE_MIN_LEAF,
                                  class_weight="balanced", random_state=SEED)


def make_forest(depth, min_leaf):
    """Random forest: many trees on random rows/features, probabilities averaged."""
    return RandomForestClassifier(n_estimators=FOREST_TREES, max_depth=depth,
                                  min_samples_leaf=min_leaf, class_weight="balanced",
                                  n_jobs=-1, random_state=SEED)


def make_boosting(rounds, leaves):
    """Gradient boosting: each new small tree corrects the errors of the previous ones."""
    # Early stopping is off: it would hold out a random slice of rows, breaking our time split.
    return HistGradientBoostingClassifier(max_iter=rounds, max_leaf_nodes=leaves,
                                          learning_rate=BOOST_LEARNING_RATE, early_stopping=False,
                                          class_weight="balanced", random_state=SEED)


def candidate_models():
    """Every (family, settings, model) combination tried on fold A."""
    candidates = []
    for c_value in LOGISTIC_C:
        candidates.append(("logistic regression", f"C={c_value}", make_logistic(c_value)))
    for depth in TREE_DEPTHS:
        candidates.append(("decision tree", f"depth={depth}", make_tree(depth)))
    for depth in FOREST_DEPTHS:
        for min_leaf in FOREST_MIN_LEAF:
            settings = f"depth={depth}, min_leaf={min_leaf}"
            candidates.append(("random forest", settings, make_forest(depth, min_leaf)))
    for rounds in BOOST_ROUNDS:
        for leaves in BOOST_LEAVES:
            settings = f"rounds={rounds}, leaves={leaves}"
            candidates.append(("gradient boosting", settings, make_boosting(rounds, leaves)))
    return candidates


def best_threshold(y_true, scores, thresholds=THRESHOLDS):
    """Try every threshold and keep the one with the highest balanced accuracy."""
    best_value, best_score = thresholds[0], 0.0
    for value in thresholds:
        predictions = (scores >= value).astype(int)
        result = balanced_accuracy_score(y_true, predictions)
        if result > best_score:
            best_value, best_score = value, result
    return best_value, best_score


def score(y_true, scores, threshold):
    """Balanced accuracy, AUC and the recall of each class at a given threshold."""
    predictions = (scores >= threshold).astype(int)
    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "auc": roc_auc_score(y_true, scores),
        "recall_churners": recall_score(y_true, predictions, pos_label=1),
        "recall_non_churners": recall_score(y_true, predictions, pos_label=0),
        "share_flagged": predictions.mean(),
        "threshold": threshold,
    }


def fit_and_predict(model, train, check):
    """Fit on the train rows and return the churn probability of each check row."""
    model.fit(train[FEATURE_COLUMNS], train["churn"])
    return model.predict_proba(check[FEATURE_COLUMNS])[:, 1]


def make_submission(test_features, test_scores, threshold, submission_template):
    """0/1 label per test id, in the template's order; the anonymous id is always 0."""
    labels = pd.Series((test_scores >= threshold).astype(int), index=test_features["userId"])
    submission = submission_template[["id"]].copy()
    submission["target"] = submission["id"].map(labels)
    submission.loc[submission["id"] == ANONYMOUS_TEST_ID, "target"] = 0
    submission["target"] = submission["target"].astype(int)
    return submission
