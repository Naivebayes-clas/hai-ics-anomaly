# BATADAL external-dataset evaluation

Protocol: `batadal-normal-transfer-v1`
Event evaluator: `batadal-event-eval-v1`

This report records the fixed PCA and Isolation Forest baselines evaluated
on BATADAL test telemetry using the published attack schedule. The schedule
is public and was inspected before this evaluation; this is an
**external-dataset evaluation, not a blind or secret test**.

The models and thresholds were fitted/calibrated using only BATADAL
Training Dataset 1, according to the frozen 60/20/20 chronological split.
Training Dataset 2 was not used. No settings were tuned using these test
results. The test and attack-list files are kept outside this repository.

## Normal-only validation

The final 20% of Training Dataset 1 contained 1,753 hourly validation rows.
Neither model produced a persistent alarm during that segment.

| Method           | Raw score FAR | Persistent alarm sample FAR | Validation alarmed hours | Alarm episodes |
| ---------------- | -------------:| ---------------------------:| ------------------------:| --------------:|
| PCA              | 0.6275%       | 0%                          | 0                        | 0              |
| Isolation Forest | 0.6845%       | 0%                          | 0                        | 0              |

These are normal-only results for this one simulated series and this
predeclared split. They do not establish a general zero-false-alarm rate or
measure attack detection.

## Test-stream point and alarm metrics

| Method           | TP  | FP  | FN  | TN    | Precision | Recall | F1     | Normal persistent FAR | Normal time alarmed | Total test alarmed hours | Longest alarm episode |
| ---------------- | ---:| ---:| ---:| -----:| ---------:| ------:| ------:| ---------------------:| -------------------:| ------------------------:| ---------------------:|
| PCA              | 80  | 6   | 327 | 1,676 | 0.9302    | 0.1966 | 0.3245 | 0.3567%               | 6 h of 1,682 h      | 86 h                     | 34 h                  |
| Isolation Forest | 0   | 0   | 407 | 1,682 | 0         | 0      | 0      | 0%                    | 0 h of 1,682 h      | 0 h                      | 0 h                   |

Point metrics and event metrics answer different questions. PCA had high
precision among its flagged samples but low point recall. Isolation Forest
did not activate a persistent alarm on the test stream, so it missed all
attack-labeled samples under this fixed alarm rule.

## Per-attack event results

Attack intervals use inclusive start and end timestamps. A “new alarm”
means an alarm activation occurred during that interval. Existing alarms
are reported separately from new activations.

| Attack ID | PCA attribution                              | PCA new-activation delay | PCA fraction of event time alarmed | Isolation Forest attribution |
| ---------:| -------------------------------------------- | ------------------------:| ----------------------------------:| ---------------------------- |
| 8         | Uncovered                                    | —                        | 0.0000                             | Uncovered                    |
| 9         | New activation                               | 22 h                     | 0.1231                             | Uncovered                    |
| 10        | New activation                               | 2 h                      | 0.9355                             | Uncovered                    |
| 11        | New activation                               | 2 h                      | 0.9355                             | Uncovered                    |
| 12        | New activation; 2 overlapping alarm episodes | 8 h                      | 0.0900                             | Uncovered                    |
| 13        | Uncovered                                    | —                        | 0.0000                             | Uncovered                    |
| 14        | New activation                               | 10 h                     | 0.1667                             | Uncovered                    |

PCA had a new activation during 5 of 7 attacks; attacks 8 and 13 were
uncovered. The activation-delay median among those five events was 8 hours.
Isolation Forest had no event coverage in this evaluation.

## Alarm episode caveat

PCA produced 6 alarm episodes over the full test stream, with 0 episode
starts during label-defined normal rows. Nevertheless, it accumulated 6
alarmed hours during normal periods. An episode can begin during an attack
and continue into a later normal interval; therefore, “zero false-alarm
episode starts on normal” does **not** mean zero false-alarm duration.
Episode-start counts, normal-time alarm fraction, total alarm duration, and
event-level results should be reported together.

## Interpretation and limitations

Under this fixed baseline and alarm rule, PCA detected some but not all
attack intervals, with several long delays. Isolation Forest did not
activate. These results show limitations of these two simple baselines;
they do not justify tuning on the same test intervals and calling the
result an independent final test.

BATADAL is a simulated C-Town water-distribution/SCADA benchmark, not a
physical-plant deployment. Further model or threshold changes make these
test results development results for those changes; a later independent
claim requires another unseen dataset or run.

The BATADAL data files are not included in this repository. Obtain them from
the official BATADAL source, follow its data-use terms, and cite the
benchmark paper as requested by the dataset maintainers.
