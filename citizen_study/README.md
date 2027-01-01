# Citizen sensing under matched information

**S2 under downward reporting bias.** [Independent follow-up](guard/RESULTS.md), [method and reproduction](guard/METHODS.md) and [first repair](negative/RESULTS.md). In 12 new simulated worlds with station-estimated dynamics, local live recall under a -12 shift rose from 21.88% to 78.66% and local RMSE fell from 18.29 to 8.30. Pure collusion controls were identical. Source-present false alarms increased and one delayed mixed stress worsened. The original AP solver was unchanged.

**S2 with estimated dynamics.** [Independent results](adaptive/RESULTS.md) and [methods](adaptive/METHODS.md). On the same 12 fresh simulator worlds, verified source recall rose from 27.46% to 85.08%. Clustered false alarms fell from 844 to 128 cell-hours. Confirmation was slower and lost sensitivity under negative bias. The joint acceptance criteria were missed.

**S2 and S15 independent check.** [Corrected entrant rule](entrant/RESULTS.md), [earlier halo-only implementation](followup/RESULTS.md) and [reproduction](followup/METHODS.md). On 12 fresh simulated worlds the corrected internal field reached 88.10% local live recall with known background dynamics. Small-source recall improved over H. Delay and collusion targets were missed. The original AP field is unchanged.

**Hidden-source concentration study.** [Results and limits](event/RESULTS.md) and [reproduction](event/METHODS.md). On 12 new simulator worlds the separate internal field reached 71.20% mean live local recall. The original AP field stayed unchanged. Delay and precision gates remain open.

**S2 extension.** [Independent hidden-source test and two-sided forcing results](extension/RESULTS.md) and [methods and reproduction](extension/METHODS.md). The internal alarm improved detection in simulation. The bounded concentration estimates still missed the local event.

This branch adds three simulations. [Design](protocol.json) was committed at 1ec63e5 before scoring. [Fresh-world implementation lock](evidence/S3/manifest.json) was pushed at 227dfde before S3. The only valid S3 output is [S3_corrected](evidence/S3_corrected). See [clock correction](CORRECTION.md) and the pre-rerun commit f814199. The original release remains unchanged. Only synthetic evidence is included.

[Numerical findings and caveats](RESULTS.md)

## Which comparison answers which question?

| Arm | Center and information available | Citizen stream |
| --- | --- | --- |
| a | Open-loop forward recurrence from public baseline 12 at epoch 0. Estimated case starts at the station map at 47. No later station assimilation | None |
| b | Current causal station and weather map with the joint residual solver | Empty tuple and empty arrival map |
| c | Same public map, Huber solver and dynamics as b | Selected records, timestamped by acquisition, available only at selection |
| d | Same forward trajectory as a, Huber solver and cap as c | Exactly the stream in c |

Within each condition a–d receive the same transition and external source specification. The original reference uses 16 regulatory stations and current weather, with model selection on [0,48). Weather conditions its interpolation dynamics. The simulator itself uses diffusion and a moving plume, not those weather transitions. Only b and c refresh their station center through the scoring period. Thus c−b isolates adding selected records to a fixed solver. c−a changes the estimator and public observations used too. In d the residual target F m(previous) + u − m is zero, checked numerically. With zero observations, zero previous correction, positive ridge and a feasible nonnegative center, the zero residual is the unique minimizer. Thus a also represents d with its citizen channel removed. This is a conditional numerical ablation at a fixed admission schedule, not a simulation of the whole network with users removed.

The stored joint scale 2.92066992547 comes from eight separate simulation calibration worlds, 6241000–6241007. It enters the observation loss for c and d only. Arm b has no data term. No citizen records enter reference selection, forward initialization or the estimated dynamics. A single fixed scale makes the c–b solver comparison possible. Its transfer to the new centers is an assumption. The joint calibration includes synthetic measurements and targets, so the robust solver is not a fully station-trained procedure.

## Joint replay and interpretation

The historical joint registration is [here](../configs/v7/reviewer_shared_resource_core_confirmation_v3.json). For every seed, replay.py runs its shared transport once. It checks contact, selected-ID/epoch/quality/time hashes, counts and configuration against the archived results. Raw arrivals, selection times and acquisition times satisfy acquisition ≤ arrival ≤ selection ≤ acquisition + 6. Only scored acquisitions are passed to the joint solver. The reported eligible count is generated citizen observations with acquisition in [48,672), timely counts arrivals within six epochs, and used counts selected observations at estimator input. An observation can affect several open-window solves. Used counts are distinct records, not iterations. Historical c uses the verified selected count and historical zero-drop policy. Its archived diagnostics do not contain a separate processed counter. New fits check the solver's actual processed count.

Both clean and negative-bias histories have identical selection hashes. Negative bias subtracts 12 at all locations for the compromised 20% from epoch 336. The stored method name severe_hotspot is historical. The allocation does not rank measured concentrations. Reuse fixes the same sensing and selection schedule under source stress, without asserting identical signed receipts after payload changes. Paired clocks are immutable live at t and reconstructed through t+6, including the numerical tail up to epoch 677. The full transport has a 24-hour drain. Public and zero-record arms are shared across attack conditions. Do not pool them as independent worlds.

All 27 entries in the joint source lock were restored. Three required the exact historical files under restore/joint. The lock only enumerates a subset of imported modules. Remaining dependencies are pinned by the new manifest. For stress, five historical files restored all 48 source hashes, plus base and protocol hashes. This avoids using the newer simulator arithmetic and method defaults. The stress trace is generated exogenously with a separate mobility stream. The joint trace shares sensing trajectories. These studies are not interchangeable.

### S1

This is retrospective, using 12 previously examined synthetic worlds. The oracle knows the exact F and u, including the moving plume. Only the contemporaneous deterministic term is used, not process noise, truth or future observation labels. The analytical comparison is an expectation bound. F = 0.9(I − 0.08L) has spectral norm at most 0.9 on this grid. With independent, zero-mean 0.35-SD innovations and nonexpansive projection, expected per-cell squared error at t is bounded by 0.81^t times the initial MSE plus 0.35²(1 − 0.81^t)/0.19. The limiting root bound is 0.803. Initial error from omitting the initial plume decays. This is neither a deterministic sample ceiling nor a guarantee when forcing is wrong.

### S2

Only the estimated condition removes both simulator inputs. Fit nonnegative lagged self and reflecting-neighbour weights to centered public maps over 47 prefix transitions, cap their sum at 0.98 and freeze a nonnegative intercept derived from the prefix mean. Open-loop drift over 624 epochs can be severe. This simple fit is one deployment proxy. It is not a bound on the best public forecaster. The remaining conditions are controlled partial-oracle sensitivities. They retain F and either reduce only the known plume component by 10%, 25% or 50%, or add an unannounced source. These are one-sided magnitude biases. No sign sweep or tuning is performed.

For the hidden source, inject 4 per epoch in a fixed interior 4×4 patch at [336,360). Propagate the increment through F to future states, preserve sensor noise and attacks and clip citizen values after adding the increment. Stations see any diffused effect. The solver gets no source indicator. Local support is 384 active cell-hours per world. Local event detection concerns exceeding a fixed concentration threshold inside the active footprint, not identifying source onset. The complement includes the plume after it leaves that footprint.

### S3

The archived four-world descriptive comparison is checked independently in history_check.json. New worlds use the original clipped quadratic residual estimator. The public map, station observations in the loss, weather transitions, all 672 observation epochs and six-step tail are held fixed. Full-horizon delivery includes late records. Timely records must arrive by acquisition + 6. Only records selected by the historical scheduler enter the twin, including the original prefix. In the drop arm, selection and network costs remain charged but the solver receives only regulatory records and their arrival times. No simulator forcing is supplied. The paired numerical equivalence check compares every live and reconstructed entry at 512 with drop. The 1024 vs 2048 comparisons are descriptive changes in bandwidth and evidence support.

## Reproduction

Use Windows and Python 3.13.2, NumPy 2.2.6, SciPy 1.17.1, psutil 7.2.2, cryptography 46.0.3, PyYAML 6.0.3. The execution host was an Intel i5-12450HX with 16 GB RAM. Use one numerical thread per process. Start in the repository root. Run the following commands in PowerShell.

~~~powershell
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_v7_shared_core_registration.py tests/test_v5_stress.py
Set-Location citizen_study
python audit_results.py S1 S2 S3
python prepare.py ../../airproof-replication
Set-Location ../../airproof-replication/citizen_study
python -m pytest -q test_joint.py
python -m pytest -q test_stress_clock.py
python stress.py smoke
python replay.py 2
python joint.py S1 2
python analysis.py S1
python joint.py S2 2
python analysis.py S2
python reachability.py
python stress.py 2
python corrected.py
python audit_results.py S1 S2 S3
~~~

Use separate Python processes for joint and stress imports. The test and stress smoke commands use a separate pilot seed. A replication directory must be new. Keep its build/selection cache to resume. An identical command skips complete verified identities and recomputes missing files. The Windows replay records peak_wset. AP_ARCHIVE can point to an existing repository root with the joint prediction arrays. They are accepted only if the historical SHA-256 matches. Without arrays, c is recomputed and checked against the archived scores. Do not mix outputs across source changes. scan.py records a local historical workspace inventory, not an input to regenerate on a clean clone. Three temporary pytest directories could not be read. No seed collision was found in the accessible history.

Each study directory contains a manifest, world JSON files, world and paired CSVs, means and contrasts, and checksums. Thresholds use the per-world 95th percentile of prefix truth only in scoring. Events are cell-hours at or above threshold, not distinct pollution episodes. No dependence on test truth in fitting. Report means of world metrics with two-sided 95% t intervals, using valid worlds for undefined event ratios. Intervals are marginal and unadjusted. Positive recall differences favor the first arm, negative RMSE and false-positive-rate differences favor it. Only the single S3 primary test carries prospective inference. Full predictions are represented by digests and sufficient statistics, not published arrays. No private inputs, manuscript or author correspondence are required.
