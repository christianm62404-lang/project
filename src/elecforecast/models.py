"""Point forecasters and their quantile counterparts used by CQR.

* ``naive_week`` (baseline): the same hour one week earlier (lag 168).
* ``naive_day``: the same hour one day earlier (lag 24), a second reference.
* ``ridge``: ridge regression on scaled lags plus one-hot hour, weekday,
  month and hour-by-day-off. Its CQR quantiles come from linear quantile
  regression on the same design.
* ``rf``: random forest. Its CQR quantiles come from a quantile regression
  forest (Meinshausen 2006) built on the same fitted trees.

Every model exposes ``fit(frame)``, ``predict(frame)`` and, when it supports
CQR, ``predict_quantiles(frame, (q_lo, q_hi))``; ``frame`` is the output of
``features.build_features``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import features as F


# --- Baselines --------------------------------------------------------------
class SeasonalNaive:
    supports_quantiles = False

    def __init__(self, lag: int):
        self.col = f"lag_{lag}"

    def fit(self, frame: pd.DataFrame) -> "SeasonalNaive":
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame[self.col].to_numpy(dtype=float)


# --- Linear -----------------------------------------------------------------
def _linear_design() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), F.LINEAR_NUMERIC),
            (
                "cat",
                OneHotEncoder(
                    categories=[
                        list(range(24)),
                        list(range(7)),
                        list(range(1, 13)),
                        list(range(48)),
                    ],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                F.LINEAR_CATEGORICAL,
            ),
        ]
    )


class RidgeModel:
    supports_quantiles = True

    def __init__(self, alpha: float = 1.0, quantile_max_rows: int = 8760):
        self.alpha = alpha
        # Linear quantile regression is a linear program; fitting it on the
        # most recent year keeps it fast without changing the point model.
        self.quantile_max_rows = quantile_max_rows
        self.pipe = make_pipeline(_linear_design(), Ridge(alpha=alpha))
        self._qmodels: dict[float, object] = {}
        self._train: pd.DataFrame | None = None

    def fit(self, frame: pd.DataFrame) -> "RidgeModel":
        self.pipe.fit(frame, frame["y"].to_numpy())
        self._train = frame
        self._qmodels = {}
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict(frame)

    def _quantile_model(self, q: float):
        if q not in self._qmodels:
            tr = self._train.iloc[-self.quantile_max_rows :]
            m = make_pipeline(
                _linear_design(), QuantileRegressor(quantile=q, alpha=0.0, solver="highs-ipm")
            )
            m.fit(tr, tr["y"].to_numpy())
            self._qmodels[q] = m
        return self._qmodels[q]

    def predict_quantiles(self, frame: pd.DataFrame, qs) -> np.ndarray:
        return np.column_stack([self._quantile_model(q).predict(frame) for q in qs])


# --- Quantile regression forest ---------------------------------------------
class QuantileForest:
    """Random forest that can also return conditional quantiles.

    Meinshausen (2006): a test point's predictive distribution puts weight
    ``(1/T) * sum_t 1[i in leaf_t(x)] / |leaf_t(x)|`` on each training target
    ``y_i``, using all training points (not only the bootstrap sample) that
    fall in the same leaf. Quantiles of that weighted empirical distribution
    estimate the conditional quantiles. The point prediction is the usual
    forest mean.

    The weight matrix is built as a sparse matrix whose columns are training
    points sorted by ``y``, so the weighted quantile of every test row is a
    cumulative sum plus a binary search, fully vectorized.
    """

    def __init__(self, **rf_kwargs):
        self.rf = RandomForestRegressor(**rf_kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuantileForest":
        y = np.asarray(y, dtype=float)
        self.rf.fit(X, y)
        order = np.argsort(y, kind="stable")
        self.y_sorted_ = y[order]
        rank = np.empty_like(order)
        rank[order] = np.arange(len(y))
        leaves = self.rf.apply(X)  # (n_train, n_trees)
        self.trees_ = []
        for t in range(leaves.shape[1]):
            lt = leaves[:, t]
            by_leaf = np.argsort(lt, kind="stable")
            uniq, start, count = np.unique(lt[by_leaf], return_index=True, return_counts=True)
            self.trees_.append((uniq, start, count, rank[by_leaf]))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.rf.predict(X)

    def weight_matrix(self, X: np.ndarray) -> sp.csr_matrix:
        """Sparse (n_test, n_train) weights, columns ordered by training y."""
        test_leaves = self.rf.apply(X)
        n_test, n_trees = test_leaves.shape
        rows_all, cols_all, w_all = [], [], []
        for t, (uniq, start, count, ranks_by_leaf) in enumerate(self.trees_):
            pos = np.searchsorted(uniq, test_leaves[:, t])
            s, c = start[pos], count[pos]
            total = int(c.sum())
            rows = np.repeat(np.arange(n_test), c)
            # Index into ranks_by_leaf: start of each leaf, then 0..count-1.
            offsets = np.repeat(s - np.concatenate([[0], np.cumsum(c)[:-1]]), c)
            idx = offsets + np.arange(total)
            rows_all.append(rows)
            cols_all.append(ranks_by_leaf[idx])
            w_all.append(np.repeat(1.0 / (c * n_trees), c))
        W = sp.coo_matrix(
            (np.concatenate(w_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
            shape=(n_test, len(self.y_sorted_)),
        ).tocsr()
        W.sum_duplicates()
        W.sort_indices()
        return W

    def predict_quantiles(self, X: np.ndarray, qs) -> np.ndarray:
        W = self.weight_matrix(X)
        csum = np.cumsum(W.data)
        indptr = W.indptr
        base = np.where(indptr[:-1] > 0, csum[np.maximum(indptr[:-1] - 1, 0)], 0.0)
        base[indptr[:-1] == 0] = 0.0
        row_total = csum[indptr[1:] - 1] - base
        out = np.empty((X.shape[0], len(qs)))
        for j, q in enumerate(qs):
            target = base + q * row_total
            # Small tolerance so q=1 does not fall off the end through rounding.
            pos = np.searchsorted(csum, target - 1e-12, side="left")
            pos = np.clip(pos, indptr[:-1], indptr[1:] - 1)
            out[:, j] = self.y_sorted_[W.indices[pos]]
        return out


class RFModel:
    supports_quantiles = True

    def __init__(
        self,
        n_estimators: int = 200,
        max_features=0.33,
        min_samples_leaf: int = 5,
        max_depth=None,
        random_state: int = 0,
        n_jobs: int = 1,
    ):
        self.qf = QuantileForest(
            n_estimators=n_estimators,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    @staticmethod
    def _X(frame: pd.DataFrame) -> np.ndarray:
        return frame[F.TREE_FEATURES].to_numpy(dtype=np.float32)

    def fit(self, frame: pd.DataFrame) -> "RFModel":
        self.qf.fit(self._X(frame), frame["y"].to_numpy())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.qf.predict(self._X(frame))

    def predict_quantiles(self, frame: pd.DataFrame, qs) -> np.ndarray:
        return self.qf.predict_quantiles(self._X(frame), qs)


# --- Factory ----------------------------------------------------------------
def make_model(name: str, params: dict, n_estimators: int = 200, seed: int = 0):
    if name == "naive_week":
        return SeasonalNaive(168)
    if name == "naive_day":
        return SeasonalNaive(24)
    if name == "ridge":
        return RidgeModel(**params)
    if name == "rf":
        return RFModel(n_estimators=n_estimators, random_state=seed, **params)
    raise ValueError(f"unknown model {name!r}")
