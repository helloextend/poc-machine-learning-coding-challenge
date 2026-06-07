# RISK-412 — Return-risk model underperforming in prod

**Priority:** High · **Reporter:** Priya N. (DS Lead) · **Assignee:** you

The return-risk model is underperforming in prod. Offline AUC was
$v13_random_auc when v1.3 shipped; prod monitoring has it at ~$prod_sim_auc
over the last 8 weeks, barely better than the old rules engine. CX planned
interception volumes around the offline number. Can you take a look?

*Deliverable: a PR against `senior/start` with the fix.*
