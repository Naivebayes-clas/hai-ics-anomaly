# HAI 23.05 Industrial Anomaly Detection Baselines

A small, reproducible research project evaluating unsupervised anomaly
detection baselines on the HIL-based Augmented ICS Security Dataset
(HAI 23.05).

This is an **offline research benchmark**, not a production intrusion
detection system. It does not connect to live PLC, DCS, or SCADA equipment.

## Dataset and data handling

HAI 23.05 contains four normal training files, two labeled test files, and
separate label files. The upstream project describes the HAI testbed and
its dataset versions in its repository and technical documentation.

Obtain the HAI 23.05 files from the official project:

- https://github.com/icsdataset/hai
- Kaggle: https://www.kaggle.com/datasets/icsdataset/hai-security-dataset

The upstream README states that its work is licensed under CC BY-SA 4.0 and
requests citation. The dataset is **not included** in this repository. Keep
the downloaded files outside this repository and check the upstream terms
before redistributing data or derived material.

Expected local files:

```text
hai-23.05/
├── hai-train1.csv
├── hai-train2.csv
├── hai-train3.csv
├── hai-train4.csv
├── hai-test1.csv
├── hai-test2.csv
├── label-test1.csv
└── label-test2.csv
```

Set the environment variable to the directory containing those files:

bash

```
export HAI_DATA_DIR="$HOME/path/to/hai-23.05"
```

The loader validates the sensor schema and timestamps. Test labels are attached only after checking row counts and timestamp alignment. Test 2 labels have minute-resolution timestamps; the loader checks minute-level row alignment before attaching labels by row.

## Evaluation protocol

`src/benchmark.py` runs fixed PCA reconstruction-error and Isolation Forest baselines:

1. A reproducible sample of rows from `hai-train1.csv` through `hai-train3.csv` is used for model fitting.
2. The first half of `hai-train4.csv` is used to calibrate score thresholds.
3. The second half of `hai-train4.csv` is reserved for normal-only validation.
4. `hai-test1.csv` and `hai-test2.csv` are evaluated with their corresponding label files.

Test labels are for reporting only; they must not be used to select thresholds or model settings if the test results are to be presented as independent evaluation.

**Important status:** test1 and test2 have already been inspected during development of this repository. Treat them as development data, not as an untouched final test set. A future final performance claim requires a genuinely unseen dataset or evaluation run.

Alarm logic uses consecutive-sample activation and clearing. Metrics include point-level performance, normal false-alarm rate, time alarmed, alarm episodes, and attack-event attribution. Event reports distinguish alarms that were already active at attack onset from new alarm activations during an attack.

## Setup

Use a dedicated Conda environment rather than installing project packages into `base`:

bash

```
conda create -n hai-project python=3.12
conda activate hai-project
python -m pip install -r requirements.txt
```

Set `HAI_DATA_DIR`, then run the loader checks and benchmark from the repository root:

bash

```
python -m pytest -q
python -m src.hai_data
python -m src.benchmark
```

Generated reports are written to `reports/` and are ignored by Git by default. Do not commit dataset files.

## Current baseline results

The checked-in code/config produce descriptive development results. The results currently inspected showed PCA outperforming Isolation Forest on the supplied test files, but both missed many attack intervals. These results are not an untouched final test and should not be presented as evidence of production readiness.

## Limitations

- HAI is a simulated/testbed dataset; benchmark performance does not imply effectiveness on a real industrial installation.
- Only PCA and Isolation Forest baselines are included.
- Thresholds are calibrated from train4; transfer to other systems, sensors, or operating regimes is unverified.
- Alarm behavior depends on the configured persistence and clear rules.
- Test1/test2 have been used during project development.
- No claim is made that the system detects unknown attacks or is suitable for operational deployment.

## Citation

Please cite the HAI dataset when publishing work that uses it. The upstream repository gives this citation:

```
@misc{hai23,
  author = {Shin, Hyeok-Ki and Lee, Woomyo and Choi, Seungoh and
            Yun, Jeong-Han and Min, Byung-Gi},
  title = {HAI security datasets},
  year = {2023},
  url = {https://github.com/icsdataset/hai}
}
```

## Licenses

The original code in this repository is licensed under the MIT License;
see `LICENSE`.

The HAI dataset is separate from this code and is not included here. The
upstream HAI repository states CC BY-SA 4.0 terms for its work. Obtain the
data from the official source, retain its attribution, and review its terms
before redistributing the data or adaptations. This repository's MIT
license does not relicense the HAI dataset.

## Development evaluation results

These results document the current development pipeline. They are not an
untouched final evaluation. The HAI test1/test2 labels have been inspected
during development and must not be presented as an independent final holdout.

### Normal-only development check: leave-one-training-run-out

For each fold, three training runs are used to fit the detectors. The
held-out run is split chronologically: the first half calibrates activation
and clear thresholds, and the second half measures normal-operation alarms.
Thresholds use the configured calibration score percentiles (99th percentile
to activate, 95th percentile to clear). The alarm state starts fresh at the
validation boundary. This experiment uses only `hai-train1.csv` through
`hai-train4.csv`; it does not use test files or attack labels.

Per-fold results:

| Held-out run | Method           | Raw score FAR | Persistent alarm FAR | Validation time alarmed | New alarm episodes/hour |
| ------------ | ---------------- | -------------:| --------------------:| -----------------------:| -----------------------:|
| train1       | PCA              | 0.596%        | 0.199%               | 0.199%                  | 0.154                   |
| train1       | Isolation Forest | 0.923%        | 1.717%               | 1.717%                  | 0.462                   |
| train2       | PCA              | 1.789%        | 2.532%               | 2.532%                  | 0.840                   |
| train2       | Isolation Forest | 0.012%        | 0.073%               | 0.073%                  | 0.025                   |
| train3       | PCA              | 0.629%        | 0.000%               | 0.000%                  | 0.000                   |
| train3       | Isolation Forest | 0.005%        | 0.000%               | 0.000%                  | 0.000                   |
| train4       | PCA              | 1.443%        | 1.430%               | 1.430%                  | 0.400                   |
| train4       | Isolation Forest | 0.303%        | 0.623%               | 0.623%                  | 0.473                   |

Across the four folds, mean persistent alarm time was 1.04% for PCA and 0.60%
for Isolation Forest. These averages hide run-to-run variation: PCA's
persistent alarm FAR ranged from 0% to 2.53%, while Isolation Forest's ranged
from 0% to 1.72%. The four runs are from one dataset, not independent plants
or operating environments. This normal-only check says nothing about attack
detection quality.

Recreate this report, with `HAI_DATA_DIR` pointing to the local HAI 23.05
directory, using:

```bash
python -m src.normal_validation

The generated fold-level and summary CSV reports are written under `reports/` and are ignored by Git.

### Attack detection development results: official test files

The following results are reported separately from the normal-only check. They come from the current fixed PCA and Isolation Forest baseline evaluated on `hai-test1.csv` and `hai-test2.csv` with their corresponding labels.

| Test file | Method           | Point F1 | Point recall | Normal-sample FAR | Attacks covered | New alarm activations during attacks |
| --------- | ---------------- | -------- | ------------ | ----------------- | --------------- | ------------------------------------ |
| test1     | PCA              | 0.5074   | 0.3566       | 0.29%             | 7/14            | 7/14                                 |
| test1     | Isolation Forest | 0.0000   | 0.0000       | 0.00%             | 0/14            | 0/14                                 |
| test2     | PCA              | 0.4073   | 0.2912       | 0.53%             | 12/38           | 12/38                                |
| test2     | Isolation Forest | 0.0340   | 0.0893       | 15.76%            | 6/38            | 1/38                                 |

An attack can be covered by an alarm that was already active at its onset; coverage is therefore not necessarily a new attack-triggered alarm. Event reports distinguish pre-existing alarms from activations during the event. Point metrics and event metrics answer different questions and should be reported separately.

Because these test labels have already been inspected during development, test1/test2 are development data for this project, not an untouched final holdout. Do not tune on these results and then describe them as independent final-test performance. A future final claim requires genuinely unseen labeled data or a new evaluation run.
