"""SVM classification functions.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 0

SVM_GRID = [
    {"svm__kernel": ["linear"], "svm__C": [0.01, 0.1, 1, 10, 100]},
    {"svm__kernel": ["rbf"], "svm__C": [0.1, 1, 10, 100, 1000],
     "svm__gamma": [1e-4, 1e-3, 1e-2, 1e-1, 1]},
]


def mi_score(X, y):
    return mutual_info_classif(X, y, random_state=RANDOM_STATE)


def make_pipeline(reduction=None, **svc_params):
    """Standardization, optional reduction ("mi" or "pca"), then SVM."""
    steps = [("scale", StandardScaler())]
    if reduction == "mi":
        steps.append(("reduce", SelectKBest(mi_score)))
    elif reduction == "pca":
        steps.append(("reduce", PCA(random_state=RANDOM_STATE)))
    steps.append(("svm", SVC(class_weight="balanced", random_state=RANDOM_STATE, **svc_params)))
    return Pipeline(steps)


def one_se_refit(param, order=None):
    """One-standard-error rule: among the settings whose mean CV score is within one
    standard error of the best, keep the simplest value of `param` (smallest number,
    or first in `order`), then the best mean score."""
    def rule(cv_results):
        mean = np.asarray(cv_results["mean_test_score"])
        n_folds = sum(k.startswith("split") and k.endswith("_test_score") for k in cv_results)
        se = np.asarray(cv_results["std_test_score"]) / np.sqrt(n_folds)
        best = np.argmax(mean)
        values = cv_results[f"param_{param}"]
        rank = np.array([order.index(v) if order else float(v) for v in values])
        ok = mean >= mean[best] - se[best]
        candidates = np.flatnonzero(ok & (rank == rank[ok].min()))
        return int(candidates[np.argmax(mean[candidates])])
    return rule


def grid_search(pipe, grid, X, y, groups, refit=True, scoring="balanced_accuracy"):
    """Grid search with leave-one-group-out cross-validation."""
    gs = GridSearchCV(pipe, grid, scoring=scoring, cv=LeaveOneGroupOut(),
                      refit=refit, n_jobs=-1)
    return gs.fit(X, y, groups=groups)


def cv_score(gs):
    """Mean CV score of the selected setting."""
    return gs.cv_results_["mean_test_score"][gs.best_index_]


def cv_se(gs):
    """Standard error of the mean CV score of the selected setting."""
    n_folds = sum(k.startswith("split") and k.endswith("_test_score") for k in gs.cv_results_)
    return gs.cv_results_["std_test_score"][gs.best_index_] / np.sqrt(n_folds)


def majority_vote(y, pred, trial):
    """One prediction per trial: the most frequent window prediction."""
    ids = np.unique(trial)
    true = np.array([y[trial == t][0] for t in ids])
    voted = np.array([np.bincount(pred[trial == t]).argmax() for t in ids])
    return ids, true, voted


def evaluate(model, X, y, trial=None):
    pred = model.predict(X)
    res = {"balanced_accuracy": balanced_accuracy_score(y, pred),
           "macro_f1": f1_score(y, pred, average="macro"),
           "pred": pred}
    if trial is not None:
        res["trial_ids"], res["trial_true"], res["trial_pred"] = majority_vote(y, pred, trial)
        res["trial_accuracy"] = np.mean(res["trial_true"] == res["trial_pred"])
    return res


def normalized_confusion(y, pred, labels):
    cm = confusion_matrix(y, pred, labels=labels).astype(float)
    return cm / cm.sum(axis=1, keepdims=True)
