import numpy as np
import pytest

from elecforecast import conformal


def test_conformal_quantile_rank():
    s = np.arange(1, 20)  # n = 19, alpha 0.1 -> k = ceil(20 * 0.9) = 18
    assert conformal.conformal_quantile(s, 0.1) == 18


def test_conformal_quantile_too_few_points_is_infinite():
    assert np.isinf(conformal.conformal_quantile(np.arange(5), 0.1))


@pytest.mark.parametrize("method", ["split", "cqr"])
def test_marginal_coverage_on_exchangeable_data(method):
    """Average coverage over many repetitions is at least 1 - alpha."""
    rng = np.random.default_rng(0)
    alpha, n_cal, n_test, reps = 0.1, 200, 200, 300
    covs = []
    for _ in range(reps):
        x = rng.uniform(0, 1, n_cal + n_test)
        y = 3 * x + rng.standard_t(3, size=x.size) * (0.5 + x)  # heavy-tailed, heteroscedastic
        pred = 3 * x
        if method == "split":
            m = conformal.SplitConformal(alpha).fit(y[:n_cal], pred[:n_cal])
            lo, hi = m.predict(pred[n_cal:])
        else:
            lo_all, hi_all = pred - 1.0, pred + 1.0  # deliberately miscalibrated quantiles
            m = conformal.CQR(alpha).fit(y[:n_cal], lo_all[:n_cal], hi_all[:n_cal])
            lo, hi = m.predict(lo_all[n_cal:], hi_all[n_cal:])
        covs.append(np.mean((y[n_cal:] >= lo) & (y[n_cal:] <= hi)))
    mean_cov = np.mean(covs)
    assert mean_cov >= 1 - alpha - 0.005
    # and not grossly conservative: upper bound is 1 - alpha + 1/(n+1)
    assert mean_cov <= 1 - alpha + 1 / (n_cal + 1) + 0.01


def test_cqr_can_shrink_a_too_wide_band():
    y = np.zeros(100)
    m = conformal.CQR(0.1).fit(y, -np.ones(100), np.ones(100))
    lo, hi = m.predict(np.array([-1.0]), np.array([1.0]))
    assert m.q_ == pytest.approx(-1.0)
    assert lo[0] == pytest.approx(0.0) and hi[0] == pytest.approx(0.0)


def test_cqr_handles_crossed_quantiles():
    m = conformal.CQR(0.1).fit(np.zeros(50), np.ones(50), -np.ones(50))
    lo, hi = m.predict(np.array([1.0]), np.array([-1.0]))
    assert lo[0] <= hi[0]
