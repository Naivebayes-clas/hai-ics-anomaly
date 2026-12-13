# BATADAL Training Dataset 2 development protocol v1

This protocol is separate from the frozen `batadal-protocol-v1` normal-only
baseline and the frozen `batadal-event-eval-v1` event evaluator. Those tags
must not be moved or rewritten.

## Purpose

Use official BATADAL Training Dataset 2 only for exploratory development.
The dataset is partially labeled and some attack intervals are approximate.
The official BATADAL page describes it as roughly six months long and
containing several attacks.

## Fixed use for this first pass

- Verify that the local file was obtained from the official BATADAL source.
- Inspect its schema, timestamps, missing values, and `ATT_FLAG` values.
- Do not fit or recalibrate models on Dataset 2 in this pass.
- Apply the existing Training Dataset 1 model and thresholds unchanged.
- Compare outputs with `ATT_FLAG` and the official approximate attack list,
  but label all such metrics as exploratory and approximate.
- Do not use Dataset 2 results to tune and then describe existing BATADAL
  test results as independent final-test performance.

Training Dataset 2 may have operating demand patterns different from the
official test data. Findings on it therefore do not establish test-set
generalization or operational readiness.

## Data handling and citation

Keep BATADAL files outside this repository. The official BATADAL page asks
users to cite the benchmark paper. The page inspected for this project did
not state an explicit data redistribution license; do not redistribute the
data unless its terms are clarified.

Any later model or threshold changes based on Dataset 2 create a new
development version. The frozen v1 tags remain historical checkpoints.
