import numpy as np
import pandas as pd
import train


def _frame(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.uniform(0, 365, n), unit="D")
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "order_id": [f"O{i}" for i in range(n)],
            "customer_id": "C0",
            "checkout_ts": ts,
            "x": x,
            "label": (x + rng.normal(scale=0.5, size=n) > 0).astype(int),
        }
    )


def test_temporal_split_holds_out_most_recent_window() -> None:
    frame = _frame()
    train_part, holdout = train.temporal_split(frame, holdout_months=3)
    assert len(train_part) + len(holdout) == len(frame)
    cutoff = frame["checkout_ts"].max() - pd.DateOffset(months=3)
    assert (train_part["checkout_ts"] <= cutoff).all()
    assert (holdout["checkout_ts"] > cutoff).all()


def test_temporal_split_never_trains_on_the_future() -> None:
    """Every training row must pre-date every holdout row -- a shuffle breaks this."""
    train_part, holdout = train.temporal_split(_frame())
    assert train_part["checkout_ts"].max() < holdout["checkout_ts"].min()


def test_fit_returns_scoring_model() -> None:
    frame = _frame()
    model = train.fit(frame, ["x"])
    proba = model.predict_proba(frame[["x"]])[:, 1]
    assert proba.shape == (len(frame),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_gain_share_sums_to_one() -> None:
    frame = _frame()
    model = train.fit(frame, ["x"])
    shares = train.gain_share(model, ["x"])
    assert abs(sum(shares.values()) - 1.0) < 1e-6
