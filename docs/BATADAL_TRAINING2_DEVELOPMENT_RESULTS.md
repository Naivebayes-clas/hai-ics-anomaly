# BATADAL Training Dataset 2: exploratory development results

Protocol: `batadal-training2-dev-v1`  
Source: BATADAL official data page  
Local data file SHA-256:
`4746beab2cfcdb5e68c7fa197a7522aecb70189d61dcc3eb1f870d2ce387068b`

This is an exploratory development analysis, not an independent test result.
PCA and Isolation Forest were fitted and calibrated using BATADAL Training
Dataset 1 only. The fitted models and thresholds were then applied to
Training Dataset 2 without refitting or recalibration.

## Dataset 2 inspection

The local CSV contains 4,177 hourly rows and 43 process features, with no
missing sensor values and timestamps from 2016-07-04 00:00 through
2016-12-25 00:00. Its `ATT_FLAG` values are:

| ATT_FLAG | Rows | Interpretation in this report |
|---:|---:|---|
| 1 | 219 | Approximate attack reference |
| -999 | 3,958 | Unlabeled; not treated as normal |

The 219 rows marked `1` form five contiguous flagged intervals. BATADAL
describes Training Dataset 2 as partially labeled and notes that some
attack labels are approximate.

## Results using Dataset 1-fitted models and thresholds

| Method | ATT_FLAG=1 samples alarmed | Approximate flagged-sample recall | Alarmed hours during ATT_FLAG=-999 |
|---|---:|---:|---:|
| PCA | 120 / 219 | 54.79% | 54 h |
| Isolation Forest | 4 / 219 | 1.83% | 3 h |

Alarmed hours during `ATT_FLAG=-999` are **unlabeled-period alarm activity**.
They are not false-alarm hours because these rows are not verified normal.

## Results by approximate flagged interval

| Interval | Approximate time range | PCA attribution | PCA new-alarm delay | Isolation Forest attribution | Isolation Forest new-alarm delay |
|---:|---|---|---:|---|---:|
| 1 | 2016-09-14 03:00 to 2016-09-15 20:00 | New activation | 12 h | Uncovered | — |
| 2 | 2016-10-09 09:00 to 2016-10-11 20:00 | New activation | 8 h | Uncovered | — |
| 3 | 2016-10-30 19:00 to 2016-11-01 07:00 | New activation | 19 h | Uncovered | — |
| 4 | 2016-11-27 04:00 to 2016-11-27 10:00 | Uncovered | — | Uncovered | — |
| 5 | 2016-12-06 21:00 to 2016-12-09 21:00 | Alarm already active at onset | — | New activation | 6 h |

These boundaries come from contiguous `ATT_FLAG=1` rows. They are approximate
references, not precise ground truth. “Alarm already active at onset” is
reported separately and is not counted as a new event-triggered activation.

## Interpretation and limitations

PCA alarmed during four of the five approximate flagged intervals, with
three new activations. Isolation Forest alarmed during one interval, with
one new activation. This comparison is exploratory because the labels are
approximate and most rows are unlabeled.

The BATADAL website states that older datasets were removed because their
demand patterns differed from those used for the later test dataset.
Therefore, this Dataset 2 analysis must not be presented as evidence of
generalization to the later BATADAL test.

No model or threshold changes were made based on these findings. If these
results are used to change the pipeline, Dataset 2 becomes development data
for those changes. Keep the earlier frozen tags unchanged.

The BATADAL data files are not included in this repository. Cite the
benchmark paper as requested by the dataset maintainers, and do not
redistribute the data unless its terms permit it.
