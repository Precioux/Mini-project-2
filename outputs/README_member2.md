# Handover Member 1 -> Member 2 (EMG, NinaPro DB1)

File: `features_member2.npz` (built by `part1_member1.ipynb`)

## Arrays

| array | shape | content |
|---|---|---|
| X_train, X_val, X_test | (3918, 70), (1644, 70), (2386, 70) | normalized features, one row per window |
| X_train_raw, X_val_raw, X_test_raw | same | the same features, not normalized |
| y_train, y_val, y_test | (3918,), (1644,), (2386,) | movement label 1-12 |
| rep_train, rep_val, rep_test | as y | repetition id 1-10 |
| trial_train, trial_val, trial_test | as y | trial index 0-119 (windows of one trial share it) |
| feature_names | (70,) | column names, e.g. `MAV_ch1` = feature MAV, EMG channel 1 |
| scaler_mean, scaler_scale | (70,) | X = (X_raw - scaler_mean) / scaler_scale, fitted on train only |

Columns are grouped by feature, then channel 1-10: MAV, RMS, WL, VAR, SSC, MOB, COMP
(mean absolute value, root mean square, waveform length, variance, slope sign changes,
Hjorth mobility, Hjorth complexity). MOB and COMP are set to 0 on flat windows.

`scaler.joblib`: the fitted StandardScaler (scikit-learn 1.9.1).

## Data

- Subject 2, exercise 1 (`S2_A1_E1.mat`), 10 channels, 100 Hz, already rectified and RMS-smoothed by the electrodes.
- Labels: `restimulus` / `rerepetition`. Rest is excluded. 12 classes.
- 12 movements x 10 repetitions = 120 trials; none removed.
- One short peak on channels 6-7 (movement 12, repetition 4, a validation trial) was linearly interpolated.
- Filter: none. Set `LOWPASS_HZ = 1` in Section 4 of the notebook and rerun to get the
  paper's 1 Hz low-pass version (saved with suffix `_lp1hz`; an approximation of the paper's filtering).

## Split (by repetition, same for every movement; see `split.json`)

- train: repetitions [1, 3, 6, 8, 10]
- val: repetitions [4, 9] (our choice)
- test: repetitions [2, 5, 7] (as in Atzori et al. 2014, Sci. Data 1:140053, doi:10.1038/sdata.2014.53)
- **Use the test set only once, at the very end.** Make every choice on train/val.

## Windows

- 200 ms (20 samples), step 50 ms (5 samples), never across a trial boundary. Neighbouring windows overlap.
- Imbalance: 257 to 398 training windows per class (about 1.5x).
  Report balanced accuracy / macro-F1, and/or use `class_weight='balanced'`.

## Cross-validation instead of the fixed validation set

Group by repetition on train+val, **use the RAW arrays** and refit the scaler inside each fold
(e.g. a scikit-learn `Pipeline`). Never split windows at random.

## Known issues

- MAV and RMS are almost identical (r = 1.00); WL is close to them (r = 0.86).
- On near-silent channels 5-7, MOB and COMP (and likely SSC) partly measure digitization noise.
- VAR has a long tail (large outliers after scaling); a log transform may be tried on validation only
  (apply log(x + small constant) to the RAW values, since some are 0, then fit the scaler again on train).
- Windows at the start and end of a trial are weak (about half the trial average) but carry the movement label.
- Amplitude drifts over repetitions in some movements, clearest in movement 7 (about 40 % weaker at the end).

## Load

```python
import numpy as np
d = np.load("outputs/features_member2.npz")
X_train, y_train, rep_train = d["X_train"], d["y_train"], d["rep_train"]
X_val, y_val, rep_val = d["X_val"], d["y_val"], d["rep_val"]
names = d["feature_names"]          # keep X_test / y_test for the final evaluation
```
