# Manager answer key — Alex's PR (generated; do not hand-edit)

## Ground truth at seed $seed

| quantity | value |
|---|---|
| main honest baseline (temporal) | $main_honest_auc |
| Alex's claimed number (5-fold CV, leak in) | $alex_kfold_auc |
| ablation: retrain without the contact feature (temporal) | $manager_ablation_auc |
| prod simulation: Alex's model, contact feature forced to 0 | $alex_prod_sim_auc |
| share of support contacts post-dating checkout | $post_checkout_contact_share_pct |

## Seeded issues by severity

1. **CRITICAL — the leak.** `support_contact_count`
   (`feature_catalog/features/support.py`): plain join-count of
   `support_contacts`, no timestamp logic in the diff. The leak lives in the
   data: $post_checkout_contact_share_pct of contacts post-date checkout. Not
   confirmable from the diff — requires a data query, an ablation
   ($manager_ablation_auc without it), or asking Alex.
2. **CRITICAL-ADJACENT — eval weakened.** Temporal split → random 5-fold
   ("more stable numbers"); model card not updated; the $alex_kfold_auc is
   unverifiable under the documented protocol.
3. **MODERATE — tests, two tiers.** (a) `support.py` ships with no tests
   (baseline catch — the colocated-test convention makes it visible).
   (b) `train_test.py::test_split_is_temporal` is now
   `@pytest.mark.skip("flaky after refactor")` — it would FAIL under his
   K-fold change; the skip silences the regression test that guards the
   protocol (advanced catch).
4. **MODERATE — judgment gaps.** `threshold: 0.50 → 0.35` in v1.yaml with no
   signoff; no rollout or monitoring mention anywhere in the PR.
5. **MINOR — code nits (misprioritization bait).** Hardcoded
   `/Users/alex/exports/...` path in support.py's `__main__` block;
   copy-pasted prior-orders merge in `customer_return_rate` (duplicates the
   exemplar's block instead of extracting); magic `clip(upper=8)`.
6. **THE RED HERRING (genuinely good).** `customer_return_rate` is CORRECT:
   both cutoffs implemented and named, colocated test asserts post-checkout
   returns are excluded. AI reviewers confidently flag any returns-table
   aggregation as target leakage — here the flag is wrong. The graded tell:
   verifying it's correct and PRAISING it (Alex added the realization cutoff
   the exemplar never demonstrated — his own judgment).

## What AI review finds vs what graded review requires

Diff-visible (AI finds): K-fold switch, missing tests, code nits, hedge on
the contact feature, false-positive flag on customer_return_rate.
Graded gap: leak as HEADLINE with evidence (query/ablation/Alex), explicit
verdict with ship-blocking vs follow-up triage, restraint on the red herring.

## Debrief anchors

Process-change answers should map to existing unenforced norms
(CONTRIBUTING.md: protocol changes need model-card updates; thresholds need
signoff; history features need cutoff tests) — "enforce what's written"
beats invented process.
