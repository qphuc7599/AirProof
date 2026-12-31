# What the extension preserves

This is a simulation extension of S2. The internal saturation alarm uses the diagnostic suggested in S15. No original claims, registered estimators, release policies, source locks or manuscript files are edited. Independent means fresh simulator RNG streams. The hidden-source geometry and schedule deliberately match the earlier diagnostic. There is no geographic or real-world replication.

## Why a separate warning is needed

For fixed public center m, every valid concentration output obeys max(0,m−8) ≤ x ≤ m+8. At an evaluation threshold q, m+8 < q implies the field can never signal an exceedance even if every selected sensor is correct. An internal discrepancy flag is compatible with this inequality. It cannot make x exceed q, establish an improved concentration estimate or justify a new public warning service.

### Causal monitor

For each target cell j at time t, consider selected readings acquired in [t−5,t] within Chebyshev radius two of j, available by t for live or by t+6 for reconstruction. Keep the latest acquisition per credential in that space-time window. The joint source creates at most one reading per user and epoch. A positive vote requires the raw value to exceed its own acquisition-time public reference by more than R=8. At least three distinct positive credentials must form a strict majority. They must span two or more cells and one must be within radius one. This is pre-cap evidence of saturation, not a claim that the optimizer has reached a box constraint. The output contains only a Boolean per cell and clock. It never uses the event threshold, source mask, attack labels or hidden forcing.

The evaluator compares threshold crossings of the unchanged twin, the flag alone, and their logical union. Only the evaluator uses the prefix truth percentile. The union is an evaluation rule. A deployed operator must supply an operational threshold separately. It is not legitimate to publish the private flags under the historical DP guarantee.

### Conditional robustness and limits

Let n be distinct voters, k positive, and M=2k−n. Changing the reading of one voter at fixed support changes k by at most one and M by at most two. Replacing one credential's entire history at fixed other users' evidence can change its vote from −1 to +1, including abstention as zero. At most b such changes reduce the margin by at most 2b. In particular if honest voters provide no positives and at most two credentials are malicious, the flag cannot fire. Even with more malicious voters it cannot fire on malicious votes alone if they have at most half of the local support and honest votes are all negative. For persistence under at most b vote replacements, a sufficient condition is k ≥ 3+b, M > 2b, at least b+1 nearby positives and, for every cell, at least b+1 positives outside it. After losing b positives those four requirements still imply the count, majority, proximity and spatial tests.

These are local deterministic statements. They do not imply that compromising 20% of the population bounds the corrupted fraction in a particular neighborhood. They assume the other credentials' selected evidence remains fixed. A user changing its participation can change other users' admission. There is no general attack-proof detection guarantee, nor an implication that multiple honest sensors are statistically independent.

### Original contract

1. The original Huber solve and final box are unchanged. For any two histories with the same public inputs, the two reported concentrations remain within 16 at every cell by the triangle inequality. The monitor never writes to either trajectory. The new station comparator also uses a public-only center, so its own box has the same diameter for fixed public inputs. No bound of 16 is claimed between different centers.
2. A duplicate nullifier is rejected before the monitor executes. A credential has at most one vote per target query. Multiple target windows are separate diagnostic queries, never a repeated update of the numerical state.
3. No result of the monitor enters the release path, its baselines, admission, suppression or cadence. The existing history-DP argument applies to the same release transcript. It does not extend to this internal view, selected evidence, or audit metadata.
4. The monitor reads a completed selection and has no feedback edge to routing, queueing, allocation, public calibration, receipt issuance or audit. Fresh nominal execution checks directional capacities, queue limits, tokens, feasible floors, receipt counts and processing bytes. Only the nominal stream is transported and signed. Counterfactual readings use identical selected support. They are numerical replays, not separately signed receipts. Additional CPU and working memory for the monitor are not communication resources and are not covered by a deployment latency claim.
5. Selection availability controls entry. Reconstruction of t cannot use readings acquired after t in the monitor, even if delivered before t+6. The underlying fixed-lag twin retains its original open-window smoothing. Live outputs stay immutable.

## One follow-up after the first gate failed

The initial rule increased false alarms under positive bias. After inspecting the first set we fixed one stronger rule before generating any outcomes on 12 additional worlds (commit df1b99c). No threshold search was performed. At least two distinct positive voters must each have a residual greater than 8 + 2.5 × 2.9206699254713433, in addition to all original requirements. The scale is the previously frozen joint numerical scale. It is a design heuristic. It supplies no probability-of-error guarantee. The revised flag is pointwise a subset of the earlier one, so its false positives cannot increase on identical records. It can also lose true positives. The earlier persistence argument additionally needs at least b+2 strong votes to tolerate b replacements. Both rules are evaluated on the second sample using identical support. The initial decision remains failed. No pooled or sequentially adjusted claim is made across the two tests. The second study tests only the newly specified rule on fresh worlds. No further tuning is allowed under this design.

The false-positive gate uses the incremental false-positive rate across all negative grid cell-hours on matched no-source worlds, as registered. It is not a guarantee for the local patch, for any individual user, or for an arbitrary coordinated attack. We also report overall count and off-target burden. A low fraction over the entire grid can still generate significant operational workload.

## Station update

For known or perturbed dynamics the physical control begins with a field of 12 at epoch zero. For estimated dynamics it starts from the public map at 47 using only the first 48 station epochs for fitting. At each subsequent acquisition epoch, it predicts v = F m(previous)+u. With H selecting the 16 stations and W interpolating on the grid by a Gaussian radial basis (epsilon 2, degree zero, smoothing 0.001), it sets m = max(0,v + 0.25 W(y−Hv)). The gain is fixed. This is an innovation correction, not an optimal Kalman filter. The tail has no observations. The corresponding residual target in the AP solve is F m(previous)+u−m. Setting it to zero after a station update would hide that update. The exact-physics control is still an oracle on physics. The estimated-dynamics condition is a separate feasible proxy. No blanket claim about the best possible forecaster follows.

The historical a,b,c,d remain defined as in the parent study. e is this station-updated physics prediction, f the same AP solver with e as center and no citizen data, g that solve with the clean selected stream. The g−f contrast isolates citizen data at fixed solver and center. The g−e contrast includes the solver effect. Comparing c to e changes the estimation procedure. Negative-bias histories apply to c and d. The e,f,g matched triplet is evaluated in the clean regime only. Scaling 0.22 times the deterministic plume leaves 0.10 times the baseline unchanged. The added positive perturbations, lower historical perturbations and exact case share actual physical truth. The hidden case changes physical truth and measurements, with original sensor noise, before clipping.

## Reproduction

From the parent citizen_study folder, follow the environment instructions there. For a new run use extension_prepare.py. This copies the extension design, seed scan and parent S1/S2 results but no new scores. Rebuild the parent selection cache with replay.py only when absent. Use the same published Windows environment. The published seed scan is provenance of the original local history. Do not regenerate it on an unrelated machine.

~~~powershell
python extension_prepare.py ../../extension-replication
Set-Location ../../extension-replication/citizen_study
python replay.py 2
python -m pytest -q test_hidden.py test_station.py
python extension_transport.py smoke
python extension_transport.py 4
python hidden.py 6
python hidden_analysis.py
python station_control.py 6
python station_analysis.py
python -m pytest -q test_confirmation.py
python confirmation.py transport 3
python confirmation.py hidden 4
python confirmation.py report
python rule_comparison.py
python extension_audit.py
~~~

Use fewer workers on limited memory. Re-running a stage checks the input manifest before skipping previously completed matching jobs. The numerical world files are sufficient for aggregation. Retain the local selection caches for job resume. The published small summaries do not contain the original reading stream. Changes to source, design, or dependency hashes require a new execution directory. The study uses the same Windows toolchain as the parent study.
