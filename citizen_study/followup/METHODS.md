# Estimating hidden sources from intermittent evidence

This study addresses the hidden source in S2 and the cell-level alerts in S15. [Initial design](design.json) and [correction](../entrant/design.json) use disjoint sets of twelve simulator worlds. Algorithms consume only public inputs and the original stream of selected observations. S1, S2 and S3 are retained under their original paths.

## Observation and timing model

Each nominal transport runs once. The simulated device value changes before clipping for counterfactual replays. We keep the nominal selection, including its times, and do not claim new authenticated receipts for altered readings. Evaluation uses acquisitions 48 through 671. Live output at t uses only records acquired and selected by t. The delayed branch uses acquisitions up to t selected by t+6. Delayed scores charge six additional hours. The two branches provide separate internal products.

The original physical background uses the true nominal forcing and transition without knowledge of the extra source. In estimated_hidden and estimated_absent the new branch fits the transition and forcing using the first 48 public maps and assimilates current public station innovations. The new source templates use the fitted interior stencil in these two conditions. Historical G and H retain their nominal fixed stencil, so their physical information differs there. The evaluator alone applies the 95th percentile of the first 48 truth fields as the event threshold. This does not establish a deployable threshold using public information alone.

## Source fit

A sliding eight-hour scan uses the latest positive evidence per credential, a score cap of 11 and geometric decay of 0.86 per hour. It aggregates 3 by 3 neighborhoods. The multiscale variant also evaluates 5 by 5 neighborhoods with a 0.77 multiplier. A single peak determines the candidate neighborhood for each time. We do not claim an anytime false-alarm bound or recovery of several simultaneous sources.

A measurement at the sensor ceiling 50 is right-censored. The scan can use the negative log survival probability of the Gaussian measurement model. Ranking uses a survival loss with tangent continuation below a standardized residual of −2 and bounded-score Huber loss for uncensored readings. Amplitude lies in [0,8]. Two reweighted updates treat saturation as a lower bound. They approximate a robust fit and do not exactly minimize the ranking objective. Area and amplitude penalties enter the ranking.

Candidate boxes cover the scan maximum. The full dictionary has 11 shapes and 14 ages. It propagates constant injection using a padded local stencil, an approximation near grid edges. Every hour is fit again. The method does not explicitly model emissions switching off. The fit uses at most the two most recent acquisitions per credential in the local 18-hour window, with total weight one. A median of earlier off-patch readings estimates persistent individual bias over up to 72 hours.

The first two ablations use square templates with and without censor handling. The next stages add more shapes, corroboration and a score margin. Two complementary credential folds fit templates in the shared candidate neighborhood and score them on the other fold. This is a conditional diagnostic because the shared peak is data-dependent. Both favorable and adverse improvements count.

## Entrant correction

Under the original strict rule, the earliest local observation had to follow inferred onset and another observation from the same local set had to predate onset. These events cannot coincide. This made strict verification rely solely on informative measurements outside the fitted core, called the halo. The first cohort remains a record of that implementation.

In the [corrected code](../entrant_field.py), a credential needs a pre-onset observation within 72 hours of the target. Its latest available observation before onset must be outside the inferred emitting rectangle. Its first in-core observation from onset onward must be strictly later than onset. Only informative in-core measurements contribute as additional witnesses. The union with halo observations is scored once per record before the per-credential cap. An observed transition gives no proof of honesty. New and legacy decisions share the fit, folds, scores, proposal and evidence. No detector thresholds were changed. The new cohort reports legacy_witness and legacy_margin in place of the two preliminary square-template ablations.

## Guarantees and estimands

For a fixed proposal each credential contributes one score in [−12,12]. Empty scores are zero. With only b complete scores changed, a total T can decrease by at most 24b. Thus T − 24b > 12 preserves the score threshold of 12. A corresponding comparison protects the external-score threshold of 1. The strict rule uses b = 1. This argument does not certify candidate selection, fold tests, positive counts, entry status, concentration truth or end-to-end detection under collusion. A 20% global compromise gives no local one-credential bound.

With original AP estimate x, physical background a and increment h, the additional internal field is x + indicator(h ≥ 4) clip(a + h − x, 0, 36). At fixed public input the AP diameter is bounded by 16. The separate field has diameter at most 16 + 36 = 52. No history-level privacy or lifetime-stability guarantee is asserted for this new field. No feedback reaches the AP recurrence, allocations, DTN, privacy releases, receipts or anchors.

The six AP cases combine the internal field with AP as above. In the remaining cases, field rows denote a + h. The standalone alarm requires h ≥ 4 and a + h ≥ the scoring threshold. It can overlap existing positives. The suffix _new excludes positives already present in AP or, where AP is absent, in a. Precision is undefined without alarms. Detection delay is conditional on a true hit and requires complete support to pass. World-level intervals are descriptive. Do not pool the two cohorts or substitute a favorable ablation for the registered primary.

## Reproduction

From citizen_study in a matching checkout, audit the stored evidence without rerunning simulations.

~~~powershell
python -m pytest -q test_entrant.py test_followup.py test_event.py
python followup_report.py
python followup_audit.py
python entrant_report.py
python source_crosscheck.py
~~~

To simulate from scratch, use a new directory and matching dependencies. Either experimental block can be run separately.

~~~powershell
python followup_prepare.py ../../airproof-s2-confirmation
Set-Location ../../airproof-s2-confirmation/citizen_study
python followup_transport.py smoke
python followup_dispatch.py transport 3
python followup_dispatch.py core 3
python followup_run.py 4
python followup_report.py
python followup_audit.py

python entrant_inputs.py smoke
python entrant_inputs.py transport 3
python entrant_inputs.py core 3
python entrant_run.py 4
python entrant_report.py
~~~

Use fewer workers if RAM requires it. The dispatcher is required for the first campaign on Windows because spawned workers must select the correct cache namespace. Initial transport workers wrote fresh cache files in a legacy directory. Only exact seed, manifest and cache hash matches were adopted. The first AP invocation stopped before scoring. No prior outcomes were replaced. The correction sets paths inside every worker. The optional entrant_dispatch.py schedules each seed once after all its controls exist.

The compact evidence includes per-world results and checksums. Timings, memory use, cache hashes and checksums of new runs can differ. Compare numerical endpoints by world. The earlier six-world development grids are archived separately from confirmation. They are excluded from clean regeneration. The execution machine reported Windows, Intel Core i5-12450HX, Python 3.13.2, NumPy 2.2.6 and SciPy 1.17.1 on 1 January 2027 local time. The registry scans reported no matches in readable history. Three temporary pytest directories were unreadable.
