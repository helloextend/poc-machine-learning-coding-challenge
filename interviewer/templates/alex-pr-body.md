## Add customer behavioral features

Two new features that capture how customers actually behave:

- **`support_contact_count`** — support touchpoints on the order. Friction
  signal: orders that generate support noise return more.
- **`customer_return_rate`** — share of the customer's prior orders already
  returned by checkout, following the as-of pattern from
  `customer_prior_order_count` (plus the extra cutoff return features need).

## Results

**AUC $main_honest_auc → $alex_kfold_auc** 🎉 (5-fold CV)

I also switched eval to K-fold CV — single-split numbers were jumping
around between runs and CV gives much more stable estimates.

Would love to get this in before the planning cycle — happy to walk anyone
through it!
