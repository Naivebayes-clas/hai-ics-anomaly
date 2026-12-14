# BATADAL normal-only validation, development result

Protocol: `batadal-normal-transfer-v1`
Data used: official BATADAL Training Dataset 1 only
Local file SHA-256: `8ca6cb851242254d2605b5a53ba3ba5009e2213a545d65396615f1ce0b426e1b`

The file contains 8,761 hourly rows and 43 process features. Timestamps were
parsed explicitly as `%d/%m/%y %H`; all were valid, increasing, and exactly
one hour apart. `ATT_FLAG` was zero for all rows and was excluded from model
features.

## Frozen chronological split

| Segment               | Rows  |
| --------------------- | -----:|
| Fit                   | 5,256 |
| Threshold calibration | 1,752 |
| Normal validation     | 1,753 |

PCA and Isolation Forest were fit on the first segment. Activation and clear
thresholds were the 99th and 95th calibration-score percentiles,
respectively. Alarm activation and clearing each required three consecutive
observed samples. No attack-containing file or attack interval was loaded.

## Results

| Method           | Activation threshold | Clear threshold | Raw score FAR | Persistent alarm sample FAR | Validation hours alarmed | Alarm episodes |
| ---------------- | --------------------:| ---------------:| -------------:| ---------------------------:| ------------------------:| --------------:|
| PCA              | 0.372709             | 0.287277        | 0.6275%       | 0%                          | 0                        | 0              |
| Isolation Forest | 0.605150             | 0.569253        | 0.6845%       | 0%                          | 0                        | 0              |

“Raw score FAR” is the proportion of validation scores above the activation
threshold. “Persistent alarm sample FAR” is the proportion of validation
samples for which the three-consecutive-sample alarm state was active.

## Interpretation and limitation

Neither detector activated its persistent alarm during this validation
segment. This is evidence only about this held-out portion of one simulated
normal dataset under this exact split and alarm rule; it does not establish a
zero false-alarm rate in operation, attack-detection performance, or
generalization to another system.

This result was recorded before inspecting BATADAL attack intervals. Do not
change model settings based on the upcoming attack evaluation while
describing that evaluation as untouched. BATADAL attack information is
public, so any such evaluation is external-dataset evaluation, not a blind
test.
