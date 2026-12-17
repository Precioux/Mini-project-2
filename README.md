# Decoding Hand Movements from Surface EMG: Classification and Joint-Angle Regression

NX-421 — Neural Signals and Signal Processing, Mini-Project 2 (Fall 2026)

We use surface EMG from the NinaPro databases to decode what the hand is doing: 
first which of 12 movements a subject performs (classification, DB1) and whether this
decoder works on new subjects, then the continuous flexion angle of five finger joints
(regression, DB8). Our variant uses the **support
vector machine** family throughout (SVC for classification, SVR for regression).

## Context

EMG decoders are used to control robotic prostheses and assistive devices from the
residual muscle activity of amputees and stroke patients. The project is split into
three parts:

- **Part 1 — Single-subject classification.** Preprocess the EMG of one subject, extract
  features, and classify 12 hand movements with an SVM.
- **Part 2 — Generalization across subjects.** Train on 26 subjects and test on a held-out
  one, to see whether a decoder transfers to a new person.
- **Part 3 — Regression of joint angles.** Predict five finger joint angles continuously
  with an SVR, for finer control than a set of discrete movements.

## Dataset

| | Part 1 | Part 2 | Part 3 |
|---|---|---|---|
| Database | [NinaPro DB1](https://ninapro.hevs.ch/instructions/DB1.html) | NinaPro DB1 | [NinaPro DB8](https://ninapro.hevs.ch/instructions/DB8.html) |
| File | `s2/S2_A1_E1.mat` (subject 2, exercise 1) | `db1/s{n}/S{n}_A1_E1.mat` (27 subjects, exercise 1) | `db8/S1_E1_A1.mat` (subject 1, acquisition 1) |
| EMG | 10 channels, 100 Hz, rectified envelope | same as Part 1 | 16 channels, 2000 Hz, raw signal |
| Task | 12 movements × 10 repetitions | same as Part 1 | 9 movements × 10 repetitions |
| Target | movement label (`restimulus`) | same as Part 1 | CyberGlove sensors 3, 6, 8, 11, 14 (thumb IP, index/middle/ring/little PIP) |

⚠️ **Note:**
> `db8/S1_E1_A1.mat` is not included in the repository (1 GB, above GitHub's file size
> limit). Download it from the DB8 page and place it at `db8/S1_E1_A1.mat`. Expected
> size: 1,000,769,862 bytes.
> The DB1 files are not included either: download them from the DB1 page and place
> subject 2 at `s2/S2_A1_E1.mat` (Part 1) and the 27 subjects at
> `db1/s1/S1_A1_E1.mat` … `db1/s27/S27_A1_E1.mat` (Part 2).

## Project structure

```bash
├── part1.ipynb               <- Part 1: preprocessing, split, features, SVM classification, feature selection
├── part2.ipynb               <- Part 2: 27 subjects, subject differences, within- vs across-subject, LOSO, number of training subjects
├── part3.ipynb               <- Part 3: preprocessing, sliding windows, features, SVR regression of joint angles
├── emg_classif.py            <- Shared functions: SVM pipeline, leave-one-repetition-out grid search, one-SE rule, evaluation
├── requirements.txt          <- Python dependencies (versions used for the committed results)
│
├── s2                        <- NinaPro DB1, subject 2 (not tracked, see above)
├── db1                       <- NinaPro DB1, 27 subjects (not tracked, see above)
├── db8                       <- NinaPro DB8, subject 1 (not tracked, see above)
│
├── outputs
│   ├── split.json                    <- Train/validation/test repetitions, written by Part 1 and reused by Parts 2 and 3
│   ├── part1_svm_results.json        <- Part 1 scores and selected hyperparameters
│   ├── part2_q3_all_windows.json     <- Part 2, Q3: subject 2, models trained on all windows (79-min run)
│   ├── part2_q4_loso.json            <- Part 2, Q4: the 27 leave-one-subject-out folds
│   ├── part2_q5_training_size.json   <- Part 2, Q5: test subject 27, trained on k subjects (1503 trainings)
│   ├── part2_q5_random_test.json     <- Part 2, Q5: random test subject (1250 trainings)
│   └── part3_svr_results.json        <- Part 3 scores and selected hyperparameters
│
└── figures                   <- Figures saved by the notebooks when they run (not tracked; q*: Part 1, p2_*: Part 2, p3_*: Part 3)
```

## Methods

### Shared choices

- **Split by repetition.** Neighbouring EMG samples are almost identical, so sets are made
  of whole repetitions, never of random samples: train 1, 3, 6, 8, 10; validation 4, 9;
  test 2, 5, 7 (test repetitions from Atzori et al., 2014). The same split is used in
  Parts 1 and 3.
- **Windows.** 200 ms windows with a 50 ms step (75 % overlap).
- **Model selection.** Grid search over a linear and an RBF kernel, cross-validated with
  one fold per training repetition. The one-standard-error rule keeps the simplest
  setting whose score is within one standard error of the best. Standardization is
  fitted inside the pipeline, on training data only.

### Part 1 — Classification (`part1.ipynb`)

- **Preprocessing**: comparison of the original and relabelled labels (the relabelled
  `restimulus` / `rerepetition` are used), per-trial quality checks (missing values,
  saturation, flat channels, duration and amplitude outliers), and interpolation of one
  isolated spike. All 120 trials are kept. The DB1 signal is already an envelope with
  94 % of its power below 10 Hz, so no further filtering is applied.
- **Features**: MAV, RMS, waveform length, variance, slope sign changes, Hjorth mobility
  and complexity, on each of the 10 channels (70 features per window).
- **Classifier**: `StandardScaler` + `SVC(class_weight="balanced")`, evaluated with
  balanced accuracy (per window) and trial accuracy (majority vote over a trial).
- **Feature selection / dimension reduction**: mutual-information selection and PCA,
  each tuned in the same grid search.

The chosen model keeps 20 features by mutual information (linear kernel, `C = 1`) and
reaches a balanced accuracy of **0.75** per window and a trial accuracy of **0.97** on
the test set. All scores are in `outputs/part1_svm_results.json`.

### Part 2 — Generalization across subjects (`part2.ipynb`)

- **Data**: exercise 1 of the 27 DB1 subjects, with the preprocessing, quality checks,
  windows and 70 features of Part 1. Three trials with a probable electrode contact loss
  are removed (3,237 trials kept).
- **Subject differences**: activation level per channel, similarity of the channel
  patterns within and between subjects, and share of each feature's variance explained
  by the subject and by the movement (η²).
- **Model**: the final Part 1 model with fixed hyperparameters (`StandardScaler`, 20
  features by mutual information, linear SVC, `C = 1`), refitted on each training set.
  Training windows are thinned to one every 200 ms to keep the ~2,800 trainings
  tractable; test windows keep the 50 ms step.
- **Evaluation**: the held-out subject is always tested on its repetitions 2, 5, 7.
  Within subject: trained on its own repetitions 1, 3, 4, 6, 8, 9, 10. Across subjects:
  trained on other subjects.
- **Analyses**: one held-out subject (Q3), leave-one-subject-out over the 27 subjects
  (Q4), and the number of training subjects (Q5: subjects 1 to k, other groups of k
  subjects, random test subjects).

| Balanced accuracy (27 subjects) | Mean ± std | Range |
|---|---|---|
| Within subject | 0.76 ± 0.07 | 0.62–0.86 |
| Across subjects (LOSO) | 0.24 ± 0.08 | 0.09–0.42 |

Chance level is 0.083. Every subject scores lower across subjects (Wilcoxon
p = 1.5 × 10⁻⁸): subjects differ more than movements, so a model trained on other people
transfers poorly. More training subjects help, with diminishing returns: averaged over
random test subjects, from 0.13 (1 subject) to 0.24–0.26 (23–26 subjects).

### Part 3 — Regression (`part3.ipynb`)

- **Preprocessing**: 4th-order Butterworth band-pass, 20–450 Hz, zero phase. No notch
  filter, as power-line interference is already removed in the published data. The joint
  angles have 99 % of their power below 1 Hz and are not filtered.
- **Split for a time series**: the recording is cut into 90 contiguous segments (rest,
  then the movement that follows), assigned to a set by repetition number. A purely
  chronological split is not possible because the movements are recorded one after the
  other. No window overlaps two segments.
- **Target**: the angle at the last sample of each window, so the prediction only uses
  past EMG.
- **Features**: MAV, RMS, waveform length, zero crossings, slope sign changes and Hjorth
  mobility, on each of the 16 channels (96 features per window).
- **Regressor**: one SVR per joint (`StandardScaler` + `SVR(epsilon=0.1)` on a
  standardized target), each with its own hyperparameters. The RBF kernel is selected
  for every joint.
- **Metrics**: R² per joint (comparable across joints with different ranges) and RMSE in
  degrees.

| Joint | Test R² | Test RMSE (deg) |
|---|---|---|
| 3 thumb IP | 0.78 | 8.1 |
| 6 index PIP | 0.78 | 11.9 |
| 8 middle PIP | 0.84 | 16.1 |
| 11 ring PIP | 0.83 | 14.7 |
| 14 little PIP | 0.83 | 15.4 |
| **mean** | **0.81** | **13.3** |

A constant prediction (mean training angle) has a mean RMSE of 31 degrees. Performance
is fairly stable in R² across joints; the differences in degrees mostly reflect the
range of each joint. The prediction is jittery from one window to the next and does not
follow slow shifts of the resting posture.

## Environment & how to run

The notebooks run on a personal laptop with Python 3.11 and standard scientific
packages. The packages and the exact versions used are listed in `requirements.txt`.

1. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Get the data files** (see the note in [Dataset](#dataset)): `s2/S2_A1_E1.mat` for
   Part 1, `db1/s{n}/S{n}_A1_E1.mat` (27 subjects) for Part 2, and `db8/S1_E1_A1.mat`
   for Part 3.
3. **Run the notebooks from the repository root**, "Run All" each time:
   `part1.ipynb` → `part2.ipynb` → `part3.ipynb`.
   `part3.ipynb` reads `outputs/split.json`, which is tracked; `part1.ipynb` only needs
   to be re-run first if the split is changed. The SVR grid search in `part3.ipynb`
   takes about 10 minutes. `part2.ipynb` takes about 15–20 minutes: it reads the saved
   results in `outputs/part2_*.json` and only trains what is missing. Retraining
   everything takes many hours (the Q5 trainings were run on EPFL's Jed cluster).

## Team

Group AD — Variant 1 (support vector machine)

- **Aghabagher Samin Mahdipour** — Part 1: preprocessing, train/validation/test split, feature extraction
- **Meriem Laataoui** — Part 1: SVM classification, evaluation, feature selection and choice of the final model
- **Maxime Noah Stettler** — Part 2: generalization across subjects
- **Kamegne Yann Eddy Sipofo** — Part 3: regression of joint angles
