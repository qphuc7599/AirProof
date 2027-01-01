# S2 · Verification under widespread under-reporting

## Protocol

This experiment keeps the [first study](../negative/METHODS.md) intact. Its twelve worlds were seen before development of this follow-up. The new 12 seeds, 2098434000 through 2098434011, were registered in 49dac14. The detector and [decision rules](design.json) were committed in c8c990c before new scoring. The local registry scan found no collisions in readable files. Three temporary pytest directories were inaccessible. All experiments are synthetic. New seeds do not constitute a new pollution archive.

The same 1,000-device protocol, 48-hour training prefix, 624 scored hours, two clocks, original AP controls, station-only dynamics and paired masks apply. Every case uses one selected trace per world. The 22 conditions combine two backgrounds with eleven scenarios. The hidden source emits in a 4 × 4 patch for 24 hours. The main broad shift is −12 on 200 devices from hour 336. In three no-source stresses a localized group mimics the signal from hour 336 while the broad shift starts at hour 330, 336 or 342. Both interventions precede clipping. Their union can exceed 200 credentials. Pure localized collusion, uncorrupted hidden source, +12 with and without source, +20 without source and localized collusion with +12 are matched preservation controls. The three methods use identical payloads. The generic sparse output is the original comparator, profile is the first repair and guard is the primary new method.

## Verification rule

The causal offset estimator, local search, penalized two-state track profile, per-device fit mass and clipping follow the [first repair](../negative/METHODS.md). The new rule only replaces decisions at acquisition times when the same negative-offset estimator is active. Outside those times the sparse output is used verbatim.

1. Determine the first observed broad shift after at least twelve inactive hours or at initialization. Mark credentials seen at that time in the previous six acquisition hours and the current hour. The availability cutoff for this set is the onset itself. A positive raw residual above six supporting a template excess of at least four must come from a credential outside that set, in the last ten acquisition hours and no earlier than onset. For estimated local and broad onsets more than three hours apart, also exclude devices visible near the estimated local rise, from eight hours before to at most two hours after, truncated to the current clock. The local rise uses the age estimate of the first nearby proposal and persists across proposals separated by at most six hours and five grid steps in Manhattan distance. This witness is distinct by visibility. Its honesty or statistical independence is not assumed.
2. External corroboration includes the original halo and entry checks, devices unseen at onset joining later and devices previously measured outside the candidate with a near-background reading during the prior 24 hours. Each identity contributes once to the external sum. The extended eligibility rule changes the interpretation of the supporting set. It leaves the per-credential bound unchanged.
3. Compare contradictory readings against both possible offsets while the signal is growing. Retain disagreement if the excess still exceeds 5.5 after the shift, if remote evidence contradicts the correction, or if a long-duration estimate declines sharply. Severe discrepancies above eight among these still veto acceptance. Same-cell comparisons also require a discrepancy after accounting for the proposed change. If the two-partition geometry test fails for a patch larger than twelve cells, require both shared-geometry validation of at least four and a leave-one-device-out sum above 36, rank at least 45 and no sharp decline. These checks condition on a fitted geometry. The external threshold 25, total above 36, freshness, spatial support and severe veto still apply.
4. For templates aged at least 18 hours, use the median ratio of corrected to predicted excess, each shifted up by two, over the most recent four hours with expectation at least eight. Ratios below 0.85 attenuate the step by a factor clipped below at zero. The factor never exceeds one. This addresses lingering predictions when the source fades.

The new information requirement can postpone detection in sparse regions. A coalition that already includes unseen devices, a weak shift missed by the geographic test, or a substantially misspecified background may defeat the rule. Observed resistance to a specified synthetic coalition is not a general security guarantee. Availability through t or t+6 is respected. No future acquisitions or attack identities are supplied to inference. The event threshold uses training truth in the evaluator only.

## Bounds and reproducibility

At a fixed proposal, visibility partition, inferred offsets and unchanged scores for all other users, replacing one clipped contribution changes a sum by at most 24. Consequently the total remains above 12 and the external sum at least one. Changes to the selected geometry, support and other decisions are outside this bound. The new attenuation maps [0,36] into [0,36]. Original AP still has radius eight and diameter sixteen. Its auxiliary private field has diameter at most 52 for fixed public inputs and the station-background variant at most 36. No changes were made to the original transport, allocation, AP solver, DP publication or accountability code. These internal estimates have no DP release guarantee.

Verify the shipped scores and reconstruct the fields from saved proposals from citizen_study.

~~~powershell
python -m pytest -q test_negative.py test_guard.py
python negative_report.py
python negative_audit.py
python guard_report.py
python guard_audit.py
~~~

Regenerate the follow-up in a fresh destination outside the repository. Python processes are separate. Lower the number of workers on memory-constrained systems.

~~~powershell
python followup_prepare.py ../../guard-reproduction
Set-Location ../../guard-reproduction/citizen_study
python guard_inputs.py smoke
python guard_inputs.py transport 3
python guard_inputs.py core 3
python guard_run.py 3
python guard_report.py
python guard_score_audit.py
~~~

The last command uses regenerated local selection and AP caches to check primary scores from saved decisions and independently compute counts, delay after threshold crossing and squared error. It does not fit the detector. Timestamps, telemetry and local cache hashes can differ. The optional retrospective guard_history.py uses the historical adaptive caches. Its compact output is included. The development scripts rely on the first study's local caches and are unnecessary for the new independent evaluation.
