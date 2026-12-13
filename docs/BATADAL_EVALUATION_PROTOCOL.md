# BATADAL evaluation protocol v1

Protocol ID: `batadal-normal-transfer-v1`

This is a separate external-dataset experiment. It does not change the HAI
development baseline tagged `v0.1.0`.

## Data roles and access

Use only the official BATADAL Training Dataset 1 for fitting, threshold
calibration, and normal-only validation. The official BATADAL page describes
Training Dataset 1 as a one-year normal C-Town simulation, Training Dataset 2
as partially labeled with attacks, and the test dataset as a three-month
attack-containing set. It requests citation of the BATADAL benchmark paper.

The BATADAL page inspected for this protocol did not show an explicit data
redistribution license. Keep source data outside this repository; do not
redistribute it unless its terms are clarified.

Before running, verify the local filename-to-role mapping against the
download source. Do not infer a file's role from its filename alone.

## Fixed normal-only protocol

1. Use chronological order; do not shuffle rows.
2. Split Training Dataset 1 into first 60% fit, next 20% calibration, final
   20% normal validation.
3. Exclude timestamps and any labels, attack flags, or metadata from model
   features. Record the exact numeric feature columns selected from
   Training Dataset 1.
4. Fail on missing, infinite, nonnumeric, duplicate-time, or non-increasing
   data in this baseline. Do not impute.
5. Fit scaling and models on the fit segment only.
6. PCA: 8 components. Isolation Forest: 200 estimators. Random seed: 42.
7. For each model, calibrate activation threshold at the 99th percentile
   and clear threshold at the 95th percentile of its calibration scores.
8. Activate and clear after 3 consecutive observed samples beyond the
   respective threshold.
9. Estimate the expected sampling interval from the median positive
   timestamp difference in Training Dataset 1. Reset consecutive-sample
   counters across gaps greater than 1.5 times that interval.
10. The final 20% is normal-only validation. Report raw score FAR, persistent
    alarm sample FAR, observed-time fraction alarmed, alarm episodes, episode
    rate per observed hour, and longest alarm duration. Do not tune settings
    based on this segment.

## Test evaluation, only after protocol freeze

After code, feature columns, configuration, and the normal-only report are
frozen, evaluate the official test data using the official attack intervals.
Do not use Training Dataset 2's approximate attack labels to tune the final
test. The BATADAL attack information is publicly available, so describe this
as an external-dataset evaluation, not a blinded or secret test.

Report point precision, recall, F1, and confusion counts; false-positive
samples and normal-time alarm burden; and per attack interval:

- alarm already active at onset;
- new alarm activation during the interval;
- event coverage;
- delay to a new activation;
- fraction of event time alarmed.

Also report total alarm duration and longest alarm episode. State how event
endpoints and timestamp gaps are handled. An alarm that began before an
attack is not a new attack-triggered activation.

If test results motivate any model or configuration changes, BATADAL becomes
development data for those changes; reserve another unseen dataset or run
for a later independent evaluation.

## Frozen event-alignment convention

Attack intervals are represented as inclusive start and end timestamps.
Both endpoints must match telemetry timestamps exactly; do not round, snap,
or infer endpoints from detector scores.

For event coverage and alarm attribution, include every telemetry row from
the start row through the end row, inclusive. An alarm counts as pre-existing
only if it was active on the sample immediately before the event starts.
A new activation during an event is reported separately.

For elapsed-time weighting, each sample represents the interval from its
timestamp to the next observed timestamp. The final sample uses the median
valid sampling interval. Gaps greater than the configured 1.5-hour limit are
excluded from observed exposure and reset consecutive-sample alarm counters.
This is the benchmark's declared interval convention; event-duration metrics
are conditional on it.
