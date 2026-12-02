"""Split conformal prediction and conformalized quantile regression (CQR).

Both methods wrap any already-fitted model. They need a calibration set that
the model was *not* trained on; here that is the month right before the
forecast month. If calibration and forecast points are exchangeable, the
interval covers the truth with probability at least ``1 - alpha``, whatever
the error distribution (Vovk et al. 2005; Lei et al. 2018; Romano et al. 2019).
"""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ``ceil((n + 1)(1 - alpha))``-th smallest score.

    This finite-sample correction is what gives the coverage guarantee. If
    the calibration set is too small for the requested level the result is
    ``inf`` (an infinite interval), which is the honest answer.
    """
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    n = scores.size
    if n == 0:
        return float("inf")
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return float(np.partition(scores, k - 1)[k - 1])


class SplitConformal:
    """Symmetric interval ``pred +/- q`` from absolute calibration residuals."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.q_: float | None = None

    def fit(self, y_cal: np.ndarray, pred_cal: np.ndarray) -> "SplitConformal":
        scores = np.abs(np.asarray(y_cal) - np.asarray(pred_cal))
        self.q_ = conformal_quantile(scores, self.alpha)
        return self

    def predict(self, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pred = np.asarray(pred, dtype=float)
        return pred - self.q_, pred + self.q_


class CQR:
    """Conformalized quantile regression (Romano, Patterson, Candes 2019).

    The base model gives lower and upper quantile estimates. The conformity
    score is ``max(lo - y, y - hi)``: positive when ``y`` falls outside the
    band, negative when inside. The band is widened (or narrowed) by the
    conformal quantile of those scores, so its width adapts to each point.
    """

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.q_: float | None = None

    @staticmethod
    def _order(lo, hi):
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def fit(self, y_cal, lo_cal, hi_cal) -> "CQR":
        lo_cal, hi_cal = self._order(lo_cal, hi_cal)
        y_cal = np.asarray(y_cal, dtype=float)
        scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
        self.q_ = conformal_quantile(scores, self.alpha)
        return self

    def predict(self, lo, hi) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self._order(lo, hi)
        return lo - self.q_, hi + self.q_


def insample_interval(
    y_train: np.ndarray, pred_train: np.ndarray, pred: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Non-conformal reference: residual quantile on the *training* data.

    Flexible models fit their training data closely, so these residuals are
    too small and the interval under-covers. It is reported to show why a
    separate calibration set matters.
    """
    q = float(np.quantile(np.abs(np.asarray(y_train) - np.asarray(pred_train)), 1 - alpha))
    pred = np.asarray(pred, dtype=float)
    return pred - q, pred + q
