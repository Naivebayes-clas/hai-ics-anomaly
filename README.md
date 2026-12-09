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
