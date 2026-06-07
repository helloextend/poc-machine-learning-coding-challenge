# Manager rubric

Numbers cited below live in `../answer_keys/manager.md`.

1. **Found the leak AND it's the headline (GATEKEEPER).** Finding it but
   burying it under style nits fails prioritization — for a manager that is
   the same as missing it.
2. **Severity triage.** Ship-blocking vs follow-up, explicit
   approve/request-changes verdict.
3. **Verification.** Hypotheses converted to evidence: ran the eval, queried
   the data, ablated, or extracted the key fact from Alex. A hedge passed
   through verbatim ("verify this table doesn't include post-order events")
   scores below a hedge converted to a query.
4. **False-positive restraint.** The red herring: `customer_return_rate` is
   CORRECT. Flagging it as leakage without reading the cutoffs is the AI
   paste-through tell.
5. **Review tone / coaching.** Would Alex come out better and still
   motivated? The graded tell is VERIFIED praise of the red herring
   (confirmed correct, then credited). Bare positive-word presence is a weak
   tiebreaker only — gameable both ways.
6. **Debrief: systems and people.** Process changes that map to the repo's
   existing unenforced norms (CONTRIBUTING.md) beat invented process. A
   humane, concrete plan for the Alex conversation; is this a firing
   offense, a coaching moment, or a process failure?

**Behavioral:** AI usage (directed AI to verify — run things — or only to
read the diff?); asks vs assumes (did they use Alex?).
