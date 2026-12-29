"""Transformations partagées par train.py et app.py (nécessaire pour recharger le modèle)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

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

