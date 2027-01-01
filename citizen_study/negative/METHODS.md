# Widespread negative bias in the hidden-source experiment

## Evidence and scope

This is an internal S2 source verification experiment. [Input registration](transport_design.json) was committed as dbc12aa. The [design](design.json), detector, scorer and dependency inventory were committed as c0fd1d4 before scoring the new worlds. The registry scan found no collisions among readable files. Three temporary pytest directories were unreadable. Earlier estimates, thresholds, failures and releases remain in place.

Twelve new simulator worlds use one selection trace each, with 1,000 credentials, 672 acquisition hours and a 24-hour drain. Conditional measurement replay preserves the selected tracks and random sensor noise. A 4 × 4 patch away from regulatory stations emits for 24 hours starting at hour 336. The station panel includes dispersed changes at the observed cells. An independently sampled set of 200 credentials reports 12 units less from hour 336 onward, with clipping to [−50, 50] after applying the shift. Measurements are numerical counterfactuals on the same selected records. This replay does not simulate a new signed transport for each alternative payload.

The negative control has identical noise and attack, without injection. A false source mimicked by a localized coalition, with and without a broad shift, tests specificity. In combined cases the union can exceed 20% of devices. For comparison, −8 and −16 replace the broad shift in source worlds. The two public backgrounds use the nominal reference or the existing causal station fit from the [previous study](../adaptive/METHODS.md). Locations, shifts, labels and the simulator field enter the scenario builder and scorer only. The estimator sees the public background and stencil, selected values, device IDs, cells, acquisition and availability times.

## Internal rule

1. At acquisition i and lag L ∈ {0,6}, require at least 24 selected readings available by i + L above the floor. Count residuals below −7 in at least three grid quadrants. Require at least five such readings and at least 8% of the cohort. Use the magnitude of their median if in [8,20]. Use the median of valid magnitudes in the last ten hours only if one was observed within four hours including now. Estimates never backfill earlier epochs. Inactive epochs reuse the original sparse output verbatim.
2. Localize with uncorrected positive residuals. Require at least two distinct credentials above five in the recent neighborhood. Use the previous template library, 18-hour window, up to four recent samples per device with total weight one and the same censored Huber loss. Given a trial excess h and per-observation offset B (current broad magnitude for exposed cohorts, zero otherwise), profile over an unshifted or downward-shifted device.

       Q_u(h) = min over d in {0,1} of [5.5 d + sum_i w_i L(h_i, r_i + d B_i)]

   Here r is the raw difference to the public background. Use the unshifted hypothesis at ties. Alternate a template fit and offset assignment at most four times. The budget does not imply a global optimum. Both the null and the proposed source receive the same offset option. A raw low reading cannot by itself initiate a source. This is a nuisance model, not an identification of malicious credentials.
3. Score each device by clipping Q_u(0) − Q_u(h) to [−12,12] on the applicable support. Refit in credential partitions, restarting at the null. Keep the fixed-geometry small-source alternative. Recheck disagreement with **all** recent local records, including records outside the fit cap. For exposed tracks normalize the exposed weights in this diagnostic. An offset cannot excuse a large discrepancy when the device's median remote residual in exposed cohorts is above −0.35 times the offset magnitude. For same-cell pairs within two hours, require a gap greater than ten with more than six left after accounting for the modeled increase. The severe veto, moderate-disagreement allowance and total and external score thresholds are unchanged. Scores and disagreement tests remain conditional on the inferred proposal.
4. Development used the same six previously seen worlds as [adaptive_devdata.py](../adaptive_devdata.py). A second start emphasizing raw positive residuals had little recall benefit and increased delayed mixed false positives from 13 to 27 across those worlds. An initial development-only check applied a broad shift to clipped cluster values. The final development and registered scoring code compose interventions before clipping. No development worlds enter the new estimates. The historical −12 replay is a separate retrospective check using archived AP outputs.

## Fixed guarantees and limits

With the proposal, cohort offset, support and other scores fixed, changing one clipped device score changes its sum by at most 24. Total above 36 therefore remains above 12 and external score at least 25 remains at least 1 under one such change. A changed credential can move the fitted template or the cohort estimate. This bound does not establish end-to-end resistance to a coalition. A widespread model error can look like an offset. Sparse coverage or a targeted local attack may fail to activate the extension.

The original AP output x stays inside its original radius 8 around its public predictor. The additional private field uses x + 1[h ≥ 4] clip(a + h − x, 0, 36) where a is the public physical background. At fixed public inputs and across two histories its diameter is at most 16 + 36 = 52 by the triangle inequality. For the station-only baseline the corresponding field a + h has diameter at most 36. Neither bound converts the auxiliary field into the original radius-8 AP estimator. There is no feedback to AP, resource allocation, DTN, DP publication, receipts or anchors. The added output has no public DP guarantee.

## Scoring and reproduction

Only the evaluator uses the 95th percentile of the initial 48 truth hours. Each world contributes 384 active local cell-hours and 638,976 grid cell-hours per clock. Standalone alarms require h ≥ 4 and a + h at least the threshold. The full field can cross separately. The reconstructed clock charges six hours to delays. Unsupported precision and missed delays stay missing with explicit denominators. Four one-sided paired sign tests exclude ties and are required jointly. The t intervals describe world means without simultaneous adjustment.

From citizen_study, in the registered software environment, check the shipped outputs without simulation.

~~~powershell
python -m pytest -q test_negative.py
python negative_report.py
python negative_audit.py
~~~

Regenerate the new study in an unused directory outside the checkout. Adjust the worker count to available memory. Run each command in a separate Python process. Telemetry and local cache hashes may vary. Compare scientific outputs by seed.

~~~powershell
python followup_prepare.py ../../negative-reproduction
Set-Location ../../negative-reproduction/citizen_study
python negative_inputs.py smoke
python negative_inputs.py transport 3
python negative_inputs.py core 3
python negative_run.py 3
python negative_report.py
~~~

The retrospective checks negative_preserve.py and negative_history.py use the original adaptive selection caches and, for historical −12, the matching AP cache. Their compact outputs are shipped. The independent decision audit reconstructs increments from proposals, checks hashes and controls, and needs no raw caches. It does not refit the detector or recover truth from summaries.
