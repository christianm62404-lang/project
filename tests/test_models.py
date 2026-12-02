import numpy as np
import pandas as pd
import pytest

from elecforecast import backtest, features
from elecforecast.models import QuantileForest, make_model


def brute_force_qrf(qf: QuantileForest, X_train, y_train, X_test, q):
    """Direct Meinshausen weights, one test point at a time."""
    tr = qf.rf.apply(X_train)
    te = qf.rf.apply(X_test)
    out = []
    order = np.argsort(y_train, kind="stable")
    for j in range(len(X_test)):
        w = np.zeros(len(y_train))
        for t in range(tr.shape[1]):
            same = tr[:, t] == te[j, t]
            w[same] += 1.0 / same.sum()
        w /= tr.shape[1]
        cw = np.cumsum(w[order])
        out.append(y_train[order][np.searchsorted(cw, q * cw[-1] - 1e-12)])
    return np.array(out)


def test_quantile_forest_matches_brute_force():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = X[:, 0] + rng.normal(scale=1 + np.abs(X[:, 1]), size=300)
    qf = QuantileForest(n_estimators=15, min_samples_leaf=5, random_state=0).fit(X[:250], y[:250])
    for q in (0.05, 0.5, 0.95):
        fast = qf.predict_quantiles(X[250:], [q])[:, 0]
        slow = brute_force_qrf(qf, X[:250], y[:250], X[250:], q)
        np.testing.assert_allclose(fast, slow)


def test_quantile_forest_quantiles_are_ordered_and_cover():
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(2000, 2))
    y = 5 * X[:, 0] + rng.normal(scale=0.2 + X[:, 1], size=2000)
    qf = QuantileForest(n_estimators=50, min_samples_leaf=10, random_state=0).fit(X[:1500], y[:1500])
    qs = qf.predict_quantiles(X[1500:], [0.05, 0.95])
    assert np.all(qs[:, 0] <= qs[:, 1])
    cov = np.mean((y[1500:] >= qs[:, 0]) & (y[1500:] <= qs[:, 1]))
    assert 0.75 < cov < 0.99


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2013-01-01", "2013-06-30 23:00", freq="h")
    y = 100 + 30 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 5, len(idx))
    return features.build_features(pd.Series(y, index=idx))


@pytest.mark.parametrize("name,params", [("naive_week", {}), ("ridge", {"alpha": 1.0}),
                                         ("rf", {"max_features": 0.5, "min_samples_leaf": 10})])
def test_models_fit_predict(frame, name, params):
    tr, te = frame.iloc[:2000], frame.iloc[2000:2100]
    m = make_model(name, params, n_estimators=20).fit(tr)
    p = m.predict(te)
    assert p.shape == (100,) and np.isfinite(p).all()
    if name != "naive_week":
        assert np.sqrt(np.mean((p - te["y"]) ** 2)) < 15
        q = m.predict_quantiles(te, (0.05, 0.95))
        assert q.shape == (100, 2)


def test_folds_do_not_overlap(frame):
    for fold in backtest.make_folds(["2013-04", "2013-05"]):
        train, cal, test = backtest.split_fold(frame, fold)
        assert train.index.max() < cal.index.min()
        assert cal.index.max() < test.index.min()
        assert test.index.min() == pd.Timestamp(fold.name + "-01")
        assert test.index.max() < fold.forecast_end
        assert cal.index.min() == pd.Timestamp(fold.name + "-01") - pd.offsets.MonthBegin(1)
