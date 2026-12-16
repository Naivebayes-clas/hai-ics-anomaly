# Industrial Anomaly Detection Baselines

A small research project comparing two ways to spot unusual behavior in sensor readings from **simulated industrial systems**:

- **PCA**, which looks for readings that differ from patterns learned from normal data.
- **Isolation Forest**, which looks for readings that seem unusual compared with normal data.

The project evaluates the methods on two separate datasets: **BATADAL**, a simulated water-distribution system, and **HAI 23.05**, a simulated industrial-control system.

> **This is an offline research project, not a production monitoring system.** It does not connect to live industrial equipment, and its results do not show that either method is ready to protect a real plant.
> **Think of the data as a long sequence of sensor readings. Some readings are labeled “attack,” and the detector switches an alarm on or off as it processes the sequence. We can judge it at two levels:**

Reading by reading: Did it flag the right individual readings?
Attack by attack and over time: Did it warn during each attack, how quickly, and for how long?
Precision and recall: individual readings
Suppose there are 100 readings labeled as attacks. The detector alarms on 20 of them, and it also alarms on 5 readings labeled normal.

Recall asks: Of all the attack readings, how many did the detector alarm on?
Here, recall is 20 out of 100, or 20%. Low recall means it missed many attack readings.

Precision asks: Of all the readings where the detector alarmed, how many were actually attack readings?
Here, it alarmed on 25 readings total, of which 20 were attacks. Precision is 20 out of 25, or 80%. Low precision means many alarms occurred on normal readings.

So, recall is about missed attacks; precision is about how trustworthy an alarmed reading is.

Event coverage: did it catch each attack period?
An attack event is a stretch of time when an attack is happening. One event may contain many attack readings.

Event coverage asks: For how many separate attack events was the alarm active at some point?

For example, if there are 10 attack events and the alarm was active during 6 of them, coverage is 6 out of 10, or 60%.

Coverage does not necessarily mean the detector noticed the attack and switched on because of it. The alarm might already have been on before the attack began. That event is covered, but the alarm may not have been triggered by the attack.

Alarm delay: how long until a new alarm starts?
Alarm delay is the time from the beginning of an attack event until the detector starts a new alarm.

For example, if an attack begins at 10:00 and a new alarm starts at 10:05, the delay is 5 minutes. A long delay means the detector eventually reacted, but slowly.

Delay is usually measured for events where a new alarm starts during the attack. If an alarm was already active before the attack, there may be no new activation to time.

Alarm duration: how long was the alarm on?
Alarm duration is the amount of time the alarm stayed active.

An alarm might start during an attack and remain on after the attack ends. That extra time matters: an alarm that stays on too long can distract operators or obscure later problems.

Duration is different from event coverage. Coverage asks did the alarm overlap an attack? Duration asks how much time was the alarm active?

False alarms: alarms when the data is normal
A false alarm occurs when the detector alarms during readings labeled normal. There are several ways to count them:

False-alarm readings: How many normal readings were alarmed?
False-alarm time: How much time was the alarm active during normal operation?
False-alarm episodes: How many separate times did an alarm start during normal operation?
These can tell different stories. For example, one alarm that stays active for an hour may count as one episode, many alarmed readings, and an hour of alarm time.

Putting it together
Imagine an attack lasts 10 minutes:

The detector alarms for only 2 minutes of it: it has partial event coverage and misses many attack readings, so recall may be low.
It starts alarming 8 minutes after the attack begins: 8-minute alarm delay.
It also alarms during normal periods: those are false alarms, reducing precision.
If it remains on for 20 minutes total, including 10 minutes after the attack ends, that is its alarm duration.
That’s why one score is not enough. Precision and recall summarize individual readings; event coverage, delay, duration, and false alarms explain whether the alarm would be useful over time.

## Dashboard screenshots

The optional dashboard displays saved CSV reports. It does not train models or rerun experiments.

### BATADAL results

<img width="1012" height="655" alt="Screenshot From 2026-12-15 19-13-38" src="https://github.com/user-attachments/assets/7f31f40e-e045-4b0b-82ee-f8ff8f03eb29" />
<img width="995" height="651" alt="Screenshot From 2026-12-15 19-13-49" src="https://github.com/user-attachments/assets/a008a54a-7aea-432b-a444-d8ec9cba57b5" />
<img width="1006" height="658" alt="Screenshot From 2026-12-15 19-14-01" src="https://github.com/user-attachments/assets/122ebbaa-90e1-4b1f-b884-e629ae59b665" />
<img width="1010" height="647" alt="Screenshot From 2026-12-15 19-14-11" src="https://github.com/user-attachments/assets/c422aef2-1f42-424b-ac31-713a32e1e2c0" />
<img width="988" height="644" alt="Screenshot From 2026-12-15 19-14-20" src="https://github.com/user-attachments/assets/b2644ced-0eb3-4fdc-b10d-77a01edc1599" />
<img width="994" height="651" alt="Screenshot From 2026-12-15 19-14-41" src="https://github.com/user-attachments/assets/9ba9e1f4-7762-4293-8e16-f3cb1d14eb81" />
<img width="1001" height="650" alt="Screenshot From 2026-12-15 19-15-00" src="https://github.com/user-attachments/assets/c17acef5-a6f8-44af-adcd-97a0d6d78531" />

### HAI results

<img width="992" height="655" alt="Screenshot From 2026-12-15 19-15-51" src="https://github.com/user-attachments/assets/0ede97a9-c026-4b0c-bb0c-477bd7f9677f" />
<img width="994" height="648" alt="Screenshot From 2026-12-15 19-16-02" src="https://github.com/user-attachments/assets/b1452a5d-0128-4863-87b0-f7044dee16e8" />
<img width="987" height="654" alt="Screenshot From 2026-12-15 19-16-12" src="https://github.com/user-attachments/assets/5250d8c3-90ca-47a9-935e-be48ce78f643" />
<img width="1009" height="646" alt="Screenshot From 2026-12-15 19-16-23" src="https://github.com/user-attachments/assets/a9db2ed0-f17d-446b-b5e3-be40b21691ab" />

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

### What we learn from this project
This project teaches more than how to run PCA and Isolation Forest. It shows how to build and evaluate an end-to-end anomaly-detection experiment:

- Prepare and validate time-series data: check timestamps, sensor columns, missing values, and label alignment instead of silently guessing how to fix problems.
- Avoid data leakage: fit models on training data and choose alarm thresholds on separate normal data, rather than using attack labels to tune the detector.
- Turn scores into alarms: a few unusual readings in a row can trigger an alarm, which is more practical than treating every isolated spike as an incident.
- Evaluate from several angles: precision and recall describe individual readings; event coverage, alarm delay, duration, and false alarms describe how the alarm behaves over time.
- Interpret results honestly: PCA did better than Isolation Forest on these particular datasets, but still missed many attacks. The evaluation supports a comparison of baselines, not a claim that either is ready for a real plant.
- Communicate limits: the datasets are simulated, the test data has been inspected during development, and unusual behavior is not necessarily the same as a confirmed equipment fault.

### What to do next

- Clarify the target. Decide whether the goal is to detect equipment faults, cyberattacks, or any unusual sensor behavior. Those are different tasks and need different labels and success criteria.
- Strengthen the evaluation. Use a genuinely unseen dataset or later time period, and keep it untouched until the method and settings are finalized. Test across different operating conditions, not just one dataset.
- Study alarm usefulness. Measure detection delay, missed events, false alarms per day or week, and how long alarms remain active. Agree on acceptable levels with the intended users.
- Investigate failure cases. Review the attacks PCA missed and the HAI test2 false alarms. Check whether the issues come from particular sensors, operating modes, threshold choices, or alarm persistence rules.
- Compare more approaches carefully. Add simple reference methods, such as per-sensor limits, and possibly other anomaly detectors. Keep the same fair data splits and report all methods with the same metrics.
- Test robustness. Check sensitivity to sensor noise, missing readings, timestamp gaps, changing operating patterns, and threshold settings.
- Improve reproducibility and presentation. Document exact data sources, configurations, and commands; make sure screenshots and reports do not expose private local paths; and keep datasets and generated files out of Git where appropriate.
