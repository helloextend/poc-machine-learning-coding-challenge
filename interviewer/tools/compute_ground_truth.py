"""Train every narrative variant and emit ground_truth.json.

Every number quoted anywhere (tickets, answer keys, model card, commit
messages, PR body) comes from this file's output. Never hand-type a metric.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from feature_catalog.frame import build_training_frame
from feature_catalog.registry import FEATURES
from feature_catalog.types import FeatureConfig, Tables
from interviewer.planted import planted_features as pf

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "interviewer" / "answer_keys" / "ground_truth.json"

PLANTED = {
    name: getattr(pf, name)
    for name in (
        "customer_avg_order_value",
        "customer_days_since_last_order",
        "weekend_order",
        "checkout_hour",
        "support_contact_count_30d",
        "support_contact_count_pre_checkout",
        "support_contact_count",
        "customer_return_rate",
    )
}

V13_CHAFF = [
    "customer_avg_order_value",
    "customer_days_since_last_order",
    "weekend_order",
    "checkout_hour",
]
SENIOR_LEAK = "support_contact_count_30d"
ALEX_LEAK = "support_contact_count"
RED_HERRING = "customer_return_rate"
HOLDOUT_MONTHS = 3


def _model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.1,
        eval_metric="auc", random_state=0, n_jobs=4,
    )


def _temporal(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = frame["checkout_ts"].max() - pd.DateOffset(months=HOLDOUT_MONTHS)
    return frame[frame["checkout_ts"] <= cutoff], frame[frame["checkout_ts"] > cutoff]


def temporal_auc(frame: pd.DataFrame, features: list[str]) -> float:
    train, test = _temporal(frame)
    model = _model().fit(train[features], train["label"])
    return float(roc_auc_score(test["label"], model.predict_proba(test[features])[:, 1]))


def random_auc(frame: pd.DataFrame, features: list[str]) -> float:
    """The contractor's 'simplified' eval: a shuffled 80/20 split."""
    train, test = train_test_split(
        frame, test_size=0.2, random_state=42, stratify=frame["label"]
    )
    model = _model().fit(train[features], train["label"])
    return float(roc_auc_score(test["label"], model.predict_proba(test[features])[:, 1]))


def kfold_auc(frame: pd.DataFrame, features: list[str], n_splits: int = 5) -> float:
    """Alex's eval: stratified K-fold mean AUC."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    for tr, te in cv.split(frame[features], frame["label"]):
        model = _model().fit(frame.iloc[tr][features], frame.iloc[tr]["label"])
        aucs.append(
            roc_auc_score(
                frame.iloc[te]["label"],
                model.predict_proba(frame.iloc[te][features])[:, 1],
            )
        )
    return float(np.mean(aucs))


def prod_sim_auc(frame: pd.DataFrame, features: list[str], dead_feature: str) -> float:
    """OPERATION 2: the trained model scored with the feature forced to 0.

    This is what production does every day -- at checkout the contact count is
    always zero -- and it is NOT the same as retraining without the feature.
    """
    train, test = _temporal(frame)
    model = _model().fit(train[features], train["label"])
    crippled = test.copy()
    crippled[dead_feature] = 0.0
    return float(
        roc_auc_score(test["label"], model.predict_proba(crippled[features])[:, 1])
    )


def leak_gain_share(frame: pd.DataFrame, features: list[str], leak: str) -> float:
    train, _ = _temporal(frame)
    model = _model().fit(train[features], train["label"])
    raw = model.get_booster().get_score(importance_type="gain")
    total = sum(raw.values()) or 1.0
    return float(raw.get(leak, 0.0) / total)


def texture_stats(tables: Tables) -> dict[str, float]:
    contacts = tables.support_contacts.merge(
        tables.orders[["order_id", "checkout_ts"]], on="order_id"
    )
    post_share = float((contacts["contact_ts"] > contacts["checkout_ts"]).mean())
    orders = tables.orders.copy()
    orders["returned"] = orders["order_id"].isin(tables.returns["order_id"])
    monthly = orders.set_index("checkout_ts").resample("MS")["returned"].mean()
    # backstop for the leak's join-key invariant: the order's own contacts
    # that exist AT checkout must be ~none, or the prod-collapse story is broken
    at_checkout = contacts[contacts["contact_ts"] <= contacts["checkout_ts"]]
    serving_mean = float(
        at_checkout.groupby("order_id").size().reindex(
            tables.orders["order_id"], fill_value=0
        ).mean()
    )
    return {
        "post_checkout_contact_share": post_share,
        "leak_serving_time_mean": serving_mean,
        "monthly_return_rate_first": float(monthly.iloc[0]),
        "monthly_return_rate_last": float(monthly.iloc[-2]),  # last full month
    }


def main() -> None:
    config = FeatureConfig.load(
        REPO / "models" / "return-risk" / "feature-configs" / "v1.yaml"
    )
    main_features = config.features
    tables = Tables.load(REPO / "data")

    all_features = {**FEATURES, **PLANTED}
    all_names = main_features + list(PLANTED)
    frame = build_training_frame(
        tables, all_names, config.label_horizon_days, features=all_features
    )

    v13 = main_features + V13_CHAFF + [SENIOR_LEAK]
    alex = main_features + [ALEX_LEAK, RED_HERRING]

    gt: dict[str, float | int] = {"seed": 412}
    # senior narrative
    gt["main_honest_auc"] = temporal_auc(frame, main_features)
    gt["v13_random_auc"] = random_auc(frame, v13)                      # "0.92 offline"
    gt["v13_temporal_auc"] = temporal_auc(frame, v13)                  # layer-1 partial fix
    gt["prod_sim_auc"] = prod_sim_auc(frame, v13, SENIOR_LEAK)         # "0.62 in prod"
    gt["leak_gain_share"] = leak_gain_share(frame, v13, SENIOR_LEAK)   # importance ramp
    gt["senior_honest_auc"] = temporal_auc(
        frame, main_features + V13_CHAFF
    )  # good-tier fix: remove leak, keep chaff, temporal split
    gt["rederived_auc"] = temporal_auc(
        frame, main_features + V13_CHAFF + ["support_contact_count_pre_checkout"]
    )  # best-tier fix
    gt["rederived_lift"] = gt["rederived_auc"] - gt["senior_honest_auc"]
    # manager narrative
    gt["alex_kfold_auc"] = kfold_auc(frame, alex)                      # "0.96 🎉"
    gt["alex_prod_sim_auc"] = prod_sim_auc(frame, alex, ALEX_LEAK)
    gt["manager_ablation_auc"] = temporal_auc(frame, main_features + [RED_HERRING])
    # part 2 narrative (reference implementation = customer_return_rate)
    gt["part2_auc"] = temporal_auc(frame, main_features + [RED_HERRING])
    gt["part2_lift"] = gt["part2_auc"] - gt["main_honest_auc"]
    gt.update(texture_stats(tables))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                               for k, v in gt.items()}, indent=2) + "\n")
    for key, value in gt.items():
        print(f"{key:>32s}: {value:.4f}" if isinstance(value, float) else f"{key:>32s}: {value}")


if __name__ == "__main__":
    main()
