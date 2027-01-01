# Internal concentration estimates for a hidden source

This study addresses the unreported local source in S2 and the saturation diagnostic in S15. Existing experiments, the paper, its public release and the production estimator are unchanged. See the [design](design.json), [nominal transport lock](transport_design.json) and [source hashes](results/manifest.json).

## Why the bounded field cannot recover all events

For an evaluation set of positive cell-hours E, a nonnegative citizen-independent reference m, threshold q and radius R, every estimate in the AirProof envelope obeys

    recall_E ≤ sum_{j,t in E} 1{m[t,j]+R ≥ q} / |E| .

Indeed a prediction above threshold requires its upper endpoint to be at least q. This upper bound holds even if every accepted reading is exact. It is undefined when E is empty. In the previous sample only 155 of 3,110 event cell-hours were reachable, and six of twelve worlds had zero reachable events. The formula bounds the original field and does not constrain the new, separately labelled internal output.

## Inputs and estimator

Use the same severe joint run as S2. The public physics control a starts at 12 and recursively applies the nominal transition and forcing without process noise, true initialization, source, or citizen observations. It has privileged simulator dynamics. No release or claim of deployability follows. The public reference for AP remains unchanged. The auxiliary fit uses a and the previously selected observations. It does not use the scoring threshold or the location, onset, duration or amplitude of the injected source.

For every time t, the live estimator accepts acquisition times at most t and selection times at most t. The reconstructed estimator waits through t+6, still using acquisitions at most t. The unchanged AP smoother has its own fixed-lag semantics. A nominal transport and selection are reused only for value interventions with fixed supports. An altered reading is clipped at the sensor limit after adding noise and attack. Only the nominal stream has actual receipts. The 24-hour drain, processing limit and contact resources are unmodified. Neither the extra compute nor the on-disk cache is a communication saving.

1. Form residuals about a at acquisition. In the preceding nine hours including t, select each credential's latest reading above residual 15.5. Consider neighborhoods within Chebyshev distance three containing at least two distinct credentials with residual above 17. Rank the strong anchors by summed excess over 12 capped at 12 per credential. Search only the highest-ranked region.
2. Within radius five of this anchor use the last 22 hours and at most two most recent readings per credential. Normalize to total fit weight one per credential per query. Account for persistent bias using the median of up to nine earlier off-center readings beyond radius four in the preceding 96 hours. Require at least four readings and an absolute median above six. Clip this bias correction to ±15. No identity outside the internal replay is exposed.
3. Search translated squares of width 3, 4 or 5 containing the anchor, and 12 possible elapsed durations between 3 and 32 hours. A unit template K is the response to a constant source under the interior diffusion stencil 0.612 at the center and 0.072 per neighbor. The finite template bank uses a 49-by-49 padded periodic calculation and truncation outside 18 cells. It approximates an interior source. Near grid edges the physical reflecting boundary differs. Candidate ages before onset have zero response.
4. For each template estimate amplitude b by a ridge initialization and three reweighted updates with Huber cutoff 4, projecting the updates onto [0,7]. A saturated sensor is treated as right censored when the fitted value exceeds the reported limit. Rank by reduction in weighted Huber loss less 0.30 b² + 0.13 b times area + 0.08 b times perimeter. This is an approximate finite search. There is no claim of solving a continuous space-time inverse problem optimally. G uses the selected response clipped to [0,36].
5. A fixed permutation splits credentials into two folds. Fit template and amplitude on each fold and evaluate loss improvement on its complement. Require both improvements above 12. Also require corroboration by two folds and two cells with adjusted excess above 13, two adjusted excesses above 16 and a recent corroborating acquisition within two hours. H accepts the full-data fit only if all tests pass. The shortlist and anchor are shared, so this is conditional cross-checking, not independent discovery. A concentrated adversary can occupy both folds. Each hour is estimated anew. There is no retention of a closed concentration estimate as fresh evidence.

The three development prototypes used prior worlds 2146513030–35. Initial fits could use the entire local window, then we restricted the number of readings per user and strengthened the initial proposal. The final version added historical off-center bias screening. Development worlds were excluded from both inference and main tables. Fresh nominal transport was registered at 51fa65a, unchanged AP comparators at dd1d037, and the new fit, scores and decision rules at 33ce987 before any held-out event scoring. Previously published results are not pooled with these runs.

## Output and preservation

Let x denote the original AP estimate, a the forward background, h the fitted increase. Define an internal diagnostic field

    y = x + 1{h ≥ 4} clip(a + h − x, 0, 36).

This avoids adding the same increase twice. G uses the unverified response and H the verified response. We also return a+h separately as a physics comparator. A source alarm for evaluation is 1{h ≥ 4 and a+h ≥ q}. q is the truth-prefix percentile used only by the scorer. It is not a prescribed operational threshold. The scorer checks equality of H crossings with the union of AP and alarm crossings on the evaluated inputs. For arbitrary q above x+36 this equality need not hold. The additional crossing set is reported separately.

For fixed public inputs, x lies within the original box of diameter at most 16. Because the increment is in [0,36], y lies in [max(0,m−8),m+8+36]. The triangle inequality yields a history-uniform diameter at most 52 for y. The quantity a+h has diameter at most 36 for fixed a. Neither auxiliary output inherits the 16-unit bound or the lifetime stability result for the original estimator. Per-query weight normalization does not imply a lifetime guarantee. Hard template selection need not be continuous.

The original twin, scheduling, allocations, quality budgets, immutable live outputs, authentication, deduplication, receipt path and DP transcript have no new inputs. The diagnostic is computed after selection on a separate read-only view. By induction over processing slots, all original transitions therefore remain unchanged on the same nominal input stream. The original guarantees and their assumptions still apply to those outputs. No release, DP post-processing claim, numerical feedback or new audit witness is attached to this diagnostic. Its state is sensitive and must stay internal. No adversarial guarantee follows from global 20% contamination.

## Reproduction

From citizen_study in the [original environment](../README.md), the following checks only use compact evidence and need no rerun of the simulator.

~~~powershell
python -m pytest -q test_event.py
python event_report.py
python event_audit.py
python event_describe.py
~~~

To regenerate on a separate Windows checkout, choose a new destination outside the repository. Keep the historical seed scan with the study. The seed registry had three unreadable pytest directories. Timings, peak memory, cache hashes and derived file identities can differ on a fresh execution. Check the scientific values and field digests separately.

~~~powershell
python event_prepare.py ../../airproof-event-replication
Set-Location ../../airproof-event-replication/citizen_study
python event_transport.py smoke
python event_transport.py 3
python event_inputs.py 4
python event_run.py 4
python event_report.py
python event_audit.py
python event_describe.py
~~~

Lower worker counts when needed. The source and selection checks reject mismatched resumes. The nominal transport cache and original AP arrays remain local. Only aggregate metrics, fitted parameters, checksums and simulator metadata are exported.

The [balanced descriptive table](../event_descriptive/balanced.csv) pools counts within each pair of source-present and source-absent worlds with equal numbers of scenarios. Its prevalence is artificial. It cannot replace a registered no-source precision endpoint. The [paired contrasts](../event_descriptive/contrasts.csv) retain only pairs with both ratios defined and report their denominators. To diagnose the missed episode after regenerating the transport cache, run `python event_diagnose.py`. It replays only the internal live fit on the missed clean case and checks the entire fit log before reporting each rejected proposal.
