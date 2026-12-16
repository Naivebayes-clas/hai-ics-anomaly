# Industrial Anomaly Detection Baselines

A small research project comparing two ways to spot unusual behavior in sensor readings from **simulated industrial systems**:

- **PCA**, which looks for readings that differ from patterns learned from normal data.
- **Isolation Forest**, which looks for readings that seem unusual compared with normal data.

The project evaluates the methods on two separate datasets: **BATADAL**, a simulated water-distribution system, and **HAI 23.05**, a simulated industrial-control system.

> **This is an offline research project, not a production monitoring system.** It does not connect to live industrial equipment, and its results do not show that either method is ready to protect a real plant.

## Dashboard screenshots

The optional dashboard displays saved CSV reports. It does not train models or rerun experiments.

### BATADAL results

![BATADAL alarm and attack-period details]<img width="1012" height="655" alt="Screenshot From 2026-12-15 19-13-38" src="https://github.com/user-attachments/assets/7f31f40e-e045-4b0b-82ee-f8ff8f03eb29" />
![BATADAL alarm and attack-period details]<img width="995" height="651" alt="Screenshot From 2026-12-15 19-13-49" src="https://github.com/user-attachments/assets/a008a54a-7aea-432b-a444-d8ec9cba57b5" />
![BATADAL alarm and attack-period details]<img width="1006" height="658" alt="Screenshot From 2026-12-15 19-14-01" src="https://github.com/user-attachments/assets/122ebbaa-90e1-4b1f-b884-e629ae59b665" />
![BATADAL alarm and attack-period details]<img width="1010" height="647" alt="Screenshot From 2026-12-15 19-14-11" src="https://github.com/user-attachments/assets/c422aef2-1f42-424b-ac31-713a32e1e2c0" />
![BATADAL alarm and attack-period details]<img width="988" height="644" alt="Screenshot From 2026-12-15 19-14-20" src="https://github.com/user-attachments/assets/b2644ced-0eb3-4fdc-b10d-77a01edc1599" />
![BATADAL alarm and attack-period details]<img width="994" height="651" alt="Screenshot From 2026-12-15 19-14-41" src="https://github.com/user-attachments/assets/9ba9e1f4-7762-4293-8e16-f3cb1d14eb81" />
![BATADAL alarm and attack-period details]<img width="1001" height="650" alt="Screenshot From 2026-12-15 19-15-00" src="https://github.com/user-attachments/assets/c17acef5-a6f8-44af-adcd-97a0d6d78531" />

### HAI results

![BATADAL alarm and attack-period details]<img width="992" height="655" alt="Screenshot From 2026-12-15 19-15-51" src="https://github.com/user-attachments/assets/0ede97a9-c026-4b0c-bb0c-477bd7f9677f" />
![BATADAL alarm and attack-period details]<img width="994" height="648" alt="Screenshot From 2026-12-15 19-16-02" src="https://github.com/user-attachments/assets/b1452a5d-0128-4863-87b0-f7044dee16e8" />
![BATADAL alarm and attack-period details]<img width="987" height="654" alt="Screenshot From 2026-12-15 19-16-12" src="https://github.com/user-attachments/assets/5250d8c3-90ca-47a9-935e-be48ce78f643" />
![BATADAL alarm and attack-period details]<img width="1009" height="646" alt="Screenshot From 2026-12-15 19-16-23" src="https://github.com/user-attachments/assets/a9db2ed0-f17d-446b-b5e3-be40b21691ab" />

## What the project does

The pipeline:

1. Checks timestamps, sensor columns, readings, and labels for common data problems.
2. Fits each detector using the designated normal training data.
3. Sets alarm thresholds using a separate portion of normal data.
4. Requires several unusual readings in a row before starting an alarm, to reduce reactions to brief spikes.
5. Compares alarms with the available labels and attack periods.
6. Saves results as CSV files in `reports/`.

The project reports both **reading-level metrics** (such as precision and recall) and **event or stream measures** (such as attack coverage, alarm duration, and alarm episodes). These measures describe different things and should be considered together.

## Main results

### BATADAL

The BATADAL test stream contains **2,089 records**: 407 labeled as attack records and 1,682 labeled as normal. The records include seven attack periods.

| Detector         | Attack records alarmed | Attack records missed | Normal records alarmed | Attack periods with a new alarm |
| ---------------- | ----------------------:| ---------------------:| ----------------------:| -------------------------------:|
| PCA              | 80 / 407               | 327 / 407             | 6 / 1,682              | 5 / 7                           |
| Isolation Forest | 0 / 407                | 407 / 407             | 0 / 1,682              | 0 / 7                           |

PCA's attack-record recall was **19.7%**. It was alarmed for 86 hours across the test stream, including six hours labeled normal. Its alarms began, on average, eight hours into the five attack periods where it raised a new alarm. Isolation Forest did not raise an alarm on the attack records in this test.

On the final 1,753 records of the normal training file used for validation, neither detector raised a persistent alarm. That is encouraging for this particular period, but it does not guarantee low false-alarm rates in other conditions.

The BATADAL attack schedule is public. Treat these results as an **external-dataset evaluation**, not as a blind or secret test.

### HAI 23.05

HAI is a separate experiment. Do not combine its results with BATADAL results.

| Test set | Detector         | Precision | Recall | F1     | Normal-sample false-alarm rate | Attacks covered | New alarms during attacks |
| -------- | ---------------- | ---------:| ------:| ------:| ------------------------------:| ---------------:| -------------------------:|
| test1    | PCA              | 0.8792    | 0.3566 | 0.5074 | 0.29%                          | 7 / 14          | 7 / 14                    |
| test1    | Isolation Forest | 0.0000    | 0.0000 | 0.0000 | 0.00%                          | 0 / 14          | 0 / 14                    |
| test2    | PCA              | 0.6771    | 0.2912 | 0.4073 | 0.53%                          | 12 / 38         | 12 / 38                   |
| test2    | Isolation Forest | 0.0210    | 0.0893 | 0.0340 | 15.76%                         | 6 / 38          | 1 / 38                    |

For test2, some attacks were covered by an alarm that was already active when the attack began. That is why attack coverage can be higher than the number of new alarms during attacks.

The project also includes a normal-only evaluation across the four HAI training runs. Its mean persistent alarm time was **1.04% for PCA** and **0.60% for Isolation Forest**. The results varied between runs, and all four runs come from one dataset, not four independent plants or operating environments.

**Important:** HAI test1 and test2 were inspected during project development. They are development data, not an untouched final test set.

## How to interpret the results

In these experiments, PCA generally performed better than Isolation Forest on the supplied test files, but it still missed many attack readings. Isolation Forest had very low detection on these tests and a high false-alarm rate on HAI test2.

An alarm can also remain active after an attack period begins or ends. For that reason, reading-level metrics, attack coverage, new alarm activations, and alarm duration provide different views of detector behavior.

These results describe performance on the documented datasets and settings only. They do **not** establish performance on a real industrial site or prove that the methods can diagnose equipment faults. The project evaluates unusual sensor behavior; anomaly detection is not automatically the same as fault diagnosis.

## Data and licensing

The datasets are **not included** in this repository. Keep downloaded data outside the repository, confirm that the files are from the expected source, and check the source's terms before sharing data or derived material.

### HAI 23.05

Get the HAI dataset from the [official HAI project](https://github.com/icsdataset/hai) or its [Kaggle dataset page](https://www.kaggle.com/datasets/icsdataset/hai-security-dataset). The upstream project requests citation and states CC BY-SA 4.0 terms for its work. The code license in this repository does not change the dataset's terms.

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

### BATADAL

Use the appropriate BATADAL files for the experiment and check their source and terms. For the normal-only experiment, the project uses Training Dataset 1. The external evaluation also requires test telemetry and published attack intervals.

Training Dataset 2 analysis uses approximate attack labels. Rows marked `ATT_FLAG=-999` are **unlabeled, not confirmed normal**. Do not count alarm activity on those rows as a false-alarm rate.

## Setup

Use a dedicated Conda environment rather than installing project packages into `base`:

```bash
conda create -n anomaly-baselines python=3.12
conda activate anomaly-baselines
python -m pip install -r requirements.txt
```

Run the test suite from the repository root:

```bash
python -m pytest -q
```

### Run the HAI pipeline

Set `HAI_DATA_DIR` to the directory containing the HAI files:

```bash
export HAI_DATA_DIR="/path/to/hai-23.05"

python -m src.hai_data
python -m src.benchmark --data-dir "$HAI_DATA_DIR" \
  --config configs/default.json
python -m src.normal_validation --data-dir "$HAI_DATA_DIR" \
  --config configs/default.json
```

### Run the BATADAL pipeline

Set the environment variables to the local BATADAL files:

```bash
export BATADAL_NORMAL_CSV="/path/to/Training-Dataset-1.csv"
export BATADAL_TEST_CSV="/path/to/test-telemetry.csv"
export BATADAL_TEST_INTERVALS_CSV="/path/to/attack-intervals.csv"

python -m src.batadal_normal_validation
python -m src.batadal_test_evaluation
```

Optional exploratory analysis on Training Dataset 2:

```bash
export BATADAL_DATASET2_CSV="/path/to/Training-Dataset-2.csv"
python -m src.batadal_training2_dev
```

The scripts write CSV reports under `reports/`. The exact reports produced depend on which scripts you run. Generated reports are ignored by Git by default; check `.gitignore` before committing files.

## Dashboard

The optional Streamlit dashboard reads available CSV files from `reports/`. It does not download datasets, rerun experiments, train models, or change settings.

From the repository root:

```bash
python -m pip install streamlit
streamlit run dashboard/app.py
```

## Limitations

- BATADAL and HAI are simulations, not real industrial plants.
- These are simple baseline detectors, not validated operational systems.
- HAI test1/test2 have been inspected during development; BATADAL's attack schedule is public.
- Results on these files do not establish performance on unseen plants, sensors, or operating conditions.
- Training Dataset 2 has approximate labels, including unlabeled rows.
- Changing a method or settings after inspecting test results makes those results development results for the changed system.
- A strong final performance claim requires genuinely unseen evaluation data and testing across relevant operating conditions.

## Citation

If you publish work using HAI, cite the dataset as requested by its upstream project:

```bibtex
@misc{hai23,
  author = {Shin, Hyeok-Ki and Lee, Woomyo and Choi, Seungoh and
            Yun, Jeong-Han and Min, Byung-Gi},
  title = {HAI security datasets},
  year = {2023},
  url = {https://github.com/icsdataset/hai}
}
```

## License

The original code in this repository is licensed under the MIT License; see `LICENSE`. Dataset files are not included, and their terms are separate from the code license.
