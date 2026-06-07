"""Assert every narrative number co-occurs at the pinned seed.

Reads interviewer/answer_keys/ground_truth.json (run `make ground-truth`
first). Exits nonzero with a per-check table if any band or ordering fails.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

GT_PATH = (
    Path(__file__).resolve().parents[2] / "interviewer" / "answer_keys" / "ground_truth.json"
)

# (low, high) inclusive bands. Spec narrative targets in comments.
BANDS: dict[str, tuple[float, float]] = {
    "main_honest_auc": (0.82, 0.86),          # "honest baseline ~0.84"
    "v13_random_auc": (0.90, 0.94),           # "offline AUC was 0.92"
    "v13_temporal_auc": (0.855, 0.895),       # "restores temporal -> ~0.87"
    "prod_sim_auc": (0.58, 0.66),             # "prod has it at ~0.62"
    "leak_gain_share": (0.45, 0.75),          # "~60% of total gain"
    # ceiling below v13_temporal floor so bands + orderings are jointly satisfiable
    "senior_honest_auc": (0.82, 0.845),       # "correct fix lands ~0.84"
    "rederived_lift": (0.002, 0.03),          # assertion (a): modest GENUINE lift
    "alex_kfold_auc": (0.935, 0.985),         # "AUC 0.96 🎉"
    "alex_prod_sim_auc": (0.55, 0.70),        # Alex's leak collapses in prod too
    "manager_ablation_auc": (0.83, 0.875),    # "ablation shows ~0.85"
    "part2_lift": (0.015, 0.05),              # "~0.84 -> ~0.87"
    "post_checkout_contact_share": (0.85, 0.95),  # "~90% post-date checkout"
    "leak_serving_time_mean": (0.0, 0.06),    # the leak feature is dead at checkout
}

# (smaller_key, larger_key, min_gap)
ORDERINGS: list[tuple[str, str, float]] = [
    ("v13_temporal_auc", "v13_random_auc", 0.02),   # split choice genuinely moves it
    ("senior_honest_auc", "v13_temporal_auc", 0.01),  # both layers matter
    ("prod_sim_auc", "senior_honest_auc", 0.10),    # the collapse is dramatic
    ("main_honest_auc", "part2_auc", 0.015),        # part 2 earns a real lift
    ("monthly_return_rate_first", "monthly_return_rate_last", 0.03),  # drift exists
]


def main() -> None:
    gt = json.loads(GT_PATH.read_text())
    failures: list[str] = []

    print(f"{'check':<44s} {'value':>8s}  {'target':<16s} result")
    for key, (low, high) in BANDS.items():
        if key not in gt:
            print(f"{key:<44s} {'':>8s}  [{low}, {high}]  FAIL (missing from ground_truth.json)")
            failures.append(f"FAIL {key}: missing from ground_truth.json")
            continue
        value = gt[key]
        ok = low <= value <= high
        print(f"{key:<44s} {value:>8.4f}  [{low}, {high}]  {'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{key}={value:.4f} outside [{low}, {high}]")

    for small, large, gap in ORDERINGS:
        if small not in gt:
            print(f"{'FAIL ' + small:<44s} {'':>8s}  {'':16s}FAIL (missing from ground_truth.json)")
            failures.append(f"FAIL {small}: missing from ground_truth.json")
            continue
        if large not in gt:
            print(f"{'FAIL ' + large:<44s} {'':>8s}  {'':16s}FAIL (missing from ground_truth.json)")
            failures.append(f"FAIL {large}: missing from ground_truth.json")
            continue
        ok = gt[large] - gt[small] >= gap
        label = f"{large} - {small} >= {gap}"
        print(f"{label:<44s} {gt[large] - gt[small]:>8.4f}  {'':<16s}{'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(label)

    if failures:
        print(f"\n{len(failures)} calibration failure(s):")
        for failure in failures:
            print(f"  - {failure}")
        sys.exit(1)
    print("\nall narrative numbers co-occur at seed", gt["seed"])


if __name__ == "__main__":
    main()
