import os, json, warnings
import numpy as np
import pandas as pd
import joblib
<<<<<<< HEAD
import sklearn
=======
>>>>>>> d0248ae77d21d39144c675e327762e5642e2e057
from sklearn.datasets import load_breast_cancer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_predict, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, roc_auc_score
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
<<<<<<< HEAD
from features import CorrelationSelector, add_features

=======
>>>>>>> d0248ae77d21d39144c675e327762e5642e2e057
RANDOM_STATE = 42
OUT = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(OUT, exist_ok=True)

<<<<<<< HEAD
=======
class CorrelationSelector(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.95):
        self.threshold = threshold
    def fit(self, X, y=None):
        frame = pd.DataFrame(X).copy()
        corr = frame.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        self.to_drop_ = [c for c in upper.columns if (upper[c] > self.threshold).any()]
        self.keep_columns_ = [c for c in frame.columns if c not in self.to_drop_]
        return self
    def transform(self, X):
        return pd.DataFrame(X).copy()[self.keep_columns_]

def add_features(frame):
    x = frame.copy()
    x["mean circularity"] = 4*np.pi*x["mean area"] / x["mean perimeter"]**2
    x["worst circularity"] = 4*np.pi*x["worst area"] / x["worst perimeter"]**2
    x["worst/mean radius"] = x["worst radius"] / x["mean radius"]
    x["radius variability"] = x["radius error"] / x["mean radius"]
    x["concavity x points"] = x["mean concavity"] * x["mean concave points"]
    return x.replace([np.inf, -np.inf], np.nan).fillna(0)

>>>>>>> d0248ae77d21d39144c675e327762e5642e2e057
def main(force=False):
    model_path = os.path.join(OUT, "artifacts.joblib")
    if os.path.exists(model_path) and not force:
        print("Artifacts already exist:", model_path)
        return

    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    df["malignant"] = 1 - df["target"]  # projet: 1=maligne, 0=bénigne
    df = df.drop(columns="target")
    X = df.drop(columns="malignant")
    y = df["malignant"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    Xtr, Xte = add_features(X_train), add_features(X_test)

    # Classification: architecture/hyperparamètres retenus dans le notebook
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = make_pipeline(
        CorrelationSelector(0.95), StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(100, 50), alpha=0.01,
                      activation="relu", max_iter=2000, random_state=42)
    )
    # OOF scores pour choisir le seuil sur train uniquement, comme dans le notebook
    oof = cross_val_predict(pipe, Xtr, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_train, oof)
    precision, recall = precision[:-1], recall[:-1]
    valid = thresholds[recall >= 0.97]
    threshold = float(valid.max()) if len(valid) else 0.5
    classifier = pipe.fit(Xtr, y_train)

    # XAI global: permutation importance sur le jeu test (méthode du notebook)
    perm = permutation_importance(classifier, Xte, y_test, scoring="roc_auc",
                                  n_repeats=30, random_state=42, n_jobs=-1)
    global_imp = pd.Series(perm.importances_mean, index=Xte.columns).sort_values(ascending=False)

    # Segmentation: selector et scaler appris sur train, K choisi par silhouette (K=2..8)
    selector = CorrelationSelector(0.95).fit(Xtr, y_train)
    Xsel = selector.transform(Xtr)
    cluster_scaler = StandardScaler().fit(Xsel)
    Z = cluster_scaler.transform(Xsel)
    candidates = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(Z)
        candidates.append((silhouette_score(Z, labels), k, km))
    sil, best_k, kmeans = max(candidates, key=lambda t: t[0])

    # Régression: 10 variables "mean ..." et ANN sélectionné par GridSearchCV
    mean_cols = [c for c in X_train.columns if c.startswith("mean ")]
    Xreg = X_train[mean_cols]
    yreg = X_train["worst concavity"]
    cv_reg = KFold(n_splits=5, shuffle=True, random_state=42)
    reg_pipe = make_pipeline(StandardScaler(), MLPRegressor(
        solver="lbfgs", max_iter=5000, random_state=42
    ))
    reg_grid = {
        "mlpregressor__hidden_layer_sizes": [(10,), (15,), (30,)],
        "mlpregressor__alpha": [0.1, 1.0, 10.0]
    }
    reg_search = GridSearchCV(reg_pipe, reg_grid, cv=cv_reg, scoring="r2", n_jobs=-1)
    reg_search.fit(Xreg, yreg)
    regressor = reg_search.best_estimator_

    artifacts = {
        "classifier": classifier,
        "threshold": threshold,
        "global_importance": global_imp,
        "cluster_selector": selector,
        "cluster_scaler": cluster_scaler,
        "kmeans": kmeans,
        "kmeans_k": best_k,
        "silhouette": float(sil),
        "regressor": regressor,
        "mean_cols": mean_cols,
        "feature_names": list(X.columns),
<<<<<<< HEAD
        "sklearn_version": sklearn.__version__,
=======
>>>>>>> d0248ae77d21d39144c675e327762e5642e2e057
        "train_reference": Xtr.sample(min(80, len(Xtr)), random_state=42),
        "training_medians": X.median(),
        "test_auc": float(roc_auc_score(y_test, classifier.predict_proba(Xte)[:,1]))
    }
    joblib.dump(artifacts, model_path)
    print("Saved:", model_path)
    print("Classifier threshold:", threshold, "| test ROC-AUC:", artifacts["test_auc"])
    print("K-means K:", best_k, "| silhouette:", sil)
    print("Regression params:", reg_search.best_params_)

if __name__ == "__main__":
    main(force=os.environ.get("FORCE_TRAIN", "0") == "1")
