# Decision log

One entry per modelling or data decision: what we decided, why, and what is still open.
Status is either **Decided** (both partners agree) or **Proposed** (waiting for the other partner).

---

## 2026-12-05 — Project setup
**Status:** Decided (Maxime)

- **Decision:** One GitHub repo (`churn-prediction-new`). Reusable code in `src/*.py`, notebooks numbered `01_`, `02_`, … at the root. Python virtual environment in `.venv/`, with pinned versions in `requirements.txt` (pandas, numpy, pyarrow, scikit-learn, matplotlib, jupyter).
- **Why:** Small `.py` files merge cleanly between two computers, and pinned versions mean both partners get the same results.
- **Data is never committed** (`data/` is in `.gitignore`). Each partner keeps a local copy of the Kaggle files.
- **Open:** Notebook `01_data_exploration.ipynb` imports `src/exploration.py` and `src/labels.py`, which do not exist yet in this repo. They need to be written (or recovered) before the notebook can run.

---

## 2026-12-05 — What the data looks like (facts, not decisions)

- Train: 17.5M events, 19,140 users. Test: 4.4M events, 2,904 users.
- **Both files cover the same period: 2018-10-01 → 2018-11-20.** The test labels are churn between 20 Nov and 30 Nov, which happens after the data ends.
- Train has 4,271 cancellations (one per user). **Test has none:** every test user is still active at the 20 Nov cutoff.
- Cancellations drop on weekends (≈50/day vs ≈100/day on weekdays).
- Submission: columns `id,target`, one row per test user, 0/1 labels.

---

## 2026-12-05 — Cutoffs: Scheme B (snapshots every 10 days)
**Status:** Decided (Maxime), Keo to review

- **Problem 1:** The test cutoff is 20 Nov, but train has no events after 20 Nov, so we cannot build a label "churn in the next 10 days" at 20 Nov in train.
- **Problem 2:** A single cutoff gives only 663 churners (4.3%), which is too few to learn from.
- **Decision:** Build snapshots. Each row is (user, cutoff). Features use only events before the cutoff, and the label is "visits Cancellation Confirmation in the 10 days after the cutoff".
  - **Training cutoffs:** 11 Oct, 21 Oct, 31 Oct. Their label windows do not overlap, so **each churner appears exactly once**.
  - **Validation cutoff:** 10 Nov, the latest cutoff with a full 10-day future window, so it is the closest copy of the test setup. Its label window (10–20 Nov) starts after every training label window ends, so validation is strictly later in time.
  - **Final model:** retrain on all four cutoffs, then predict test users with features computed up to 20 Nov.
- **Why Scheme B:** It gives 2,427 training churners instead of 663, about 3.7 times more. The web sources (Sparkify projects, the KKBox competition paper, rolling-window churn papers) use the same snapshot design.
- **Rejected alternatives:**
  - Scheme C (every 5 days) gives 4,021 churn rows but only 2,444 different churners, so each churner appears about twice with near-identical features.
  - Scheme D (daily) gives 19k churn rows, but each churner appears about 7 times, so the dataset looks bigger than it really is. We may test C later as an experiment.

| Set | Cutoffs | Rows | Churn rows | Rate |
|---|---|---|---|---|
| Training | 11, 21, 31 Oct | 45,158 | 2,427 | 5.4% |
| Validation | 10 Nov | 15,276 | 663 | 4.3% |

- **Open:**
  - The same user can appear at several cutoffs (as a non-churner, then maybe later as a churner). This is not leakage, because validation is later in time, but the report should say so.
  - The 11 Oct cutoff has only 10 days of history, against 50 days before the 20 Nov test cutoff. Features must use **fixed windows that fit in 10 days** (e.g. "last 7 days", plus a ratio like "last 3 days vs last 7 days"), not "all history". Otherwise the same feature would mean different things at different cutoffs. "Days since registration" is fine, because `registration` is given for every user.
  - The churn rate falls slightly over time (5.4% in training → 4.3% at validation), so the threshold must be tuned on validation, not on training.

---

## 2026-12-05 — Class imbalance: class weights and a tuned threshold
**Status:** Decided (Maxime)

- **Decision:**
  1. Train every model with class weights (`class_weight="balanced"` in scikit-learn, or the equivalent setting in boosting libraries), so a missed churner costs as much in total as all non-churners together.
  2. Models output a churn probability. We pick the decision threshold that **maximises balanced accuracy on the 10 Nov validation set** and use that threshold for the test submission (0/1 labels).
- **Why:** Only about 5% of rows are churners. Without weights, a model can score 95% plain accuracy by always saying "no churn", which is worth only 0.5 balanced accuracy. The default 0.5 threshold is not optimal for balanced accuracy.
- **Open:** When we retrain on all four cutoffs for the final model, we reuse the validation threshold. Optionally we can check that it is stable, e.g. by also tuning it on a 31 Oct validation run.

---

## 2026-12-05 — Users who already churned before the cutoff: drop them
**Status:** Proposed (Maxime), to confirm with Keo

- **Decision:** At each cutoff, keep only users who have at least one event before the cutoff and have **not** cancelled before it.
- **Why:** Every test user is still active at the 20 Nov cutoff (zero cancellations in test). Users who already left cannot churn again, so keeping them would teach the model a situation it never meets on test.
- **Open:** None.

---

## 2026-12-05 — Anonymous test id `1261737`: always predict 0
**Status:** Decided (Maxime), Keo to review

- **Finding:** In test, all 653,681 logged-out and guest events (`auth` = "Logged Out" or "Guest") belong to one id, `1261737`. That is about 15% of test events. It has no gender, both paid and free levels, and pages that never appear in train (`Login`, `Register`, `Submit Registration`). Train has no such events. This id is a bucket for anonymous traffic, not a real user, but it is in the submission file.
- **Decision:**
  1. Always predict **0** for `1261737`. An anonymous session cannot visit Cancellation Confirmation, which requires being logged in.
  2. Leave this id out of feature building and out of any comparison between train and test.
- **Why:** Its features (650k events, mostly `Home` and `Login`) look nothing like any training user, so a model prediction for it would be meaningless.
- **Open:** None. It is one row out of 2,904, so its effect on the score is tiny either way.

---

## 2026-12-05 — Feature set (v1): one shared table, preprocessing per model
**Status:** Decided (Maxime), Keo to review

- **Decision:** `src/features.py` builds 18 features per (user, cutoff) from events in the **last 7 days** (recency: last 10 days) before the cutoff:
  - activity: songs, active days, sessions
  - recency: days since last event, capped at 10
  - per-song rates: thumbs up, thumbs down, adverts, errors, playlist adds, friend adds (each divided by songs + 1)
  - intent counts: Downgrade, Submit Downgrade, Upgrade, Help, Settings
  - account: paid at cutoff, plan changed in the window, days since registration
- **Never used:** `Cancel` and `Cancellation Confirmation` (the churn event itself), any event at or after the cutoff, gender, location, song and artist names.
- **All models share the same table.** Only their preprocessing differs:
  - logistic regression: `log1p` on counts, then `StandardScaler`, inside a Pipeline fitted on training rows only
  - tree models: raw features, because trees only compare a feature with a split value, so scaling changes nothing
- **Why:** Keeps the model comparison fair, and gives one feature story to explain. Windows fit in the 10 days of history available at the 11 Oct cutoff.
- **Checks (notebook 02):**
  - No missing values.
  - Labels align with `make_labels`.
  - One user checked by hand.
  - The best single-feature AUC is only about 0.65 (activity), so expect modest scores.

---

## 2026-12-05 — Drop `recent_song_share`
**Status:** Decided (Maxime)

- **Finding:** Its mean is 0.48 at validation vs 0.37 on test, because the 3 days before each cutoff fall on different weekdays (before 20 Nov, a Tuesday, they are Sat–Mon, which includes a weekend). It has almost no signal (AUC 0.52).
- **Decision:** Removed from `src/features.py`. All remaining windows are 7 days (10 for recency), and each 7-day window contains every weekday once, so they are safe.

---

## 2026-12-05 — Test users are more active than validation users
**Status:** Open finding

- At 20 Nov, test users play about 40% more songs than eligible users at 10 Nov, and show more Downgrade/Help/Settings visits.
- Activity goes with churn, so test may hold a higher churn share than validation (4.3%).
- **To do in notebook 03:** compare the share of predicted churners on validation vs test before trusting the tuned threshold.

---

## 2026-12-05 — Model selection: two folds over time
**Status:** Decided (Maxime), Keo to review

- **Decision:**
  - **Fold A** (train 11 + 21 Oct, check 31 Oct) chooses each model's settings from a small grid.
  - **Fold B** (train 11 + 21 + 31 Oct, check 10 Nov) compares the chosen models and sets the decision threshold.
  - **Submission model:** retrained on all four cutoffs with the fold-A settings and the fold-B threshold.
- **Why:** Choosing settings and the threshold on the same 10 Nov data would make its score too optimistic. Fold A keeps the setting choices away from 10 Nov and gives a check that the threshold transfers.
- **Models:** all `class_weight="balanced"`. Logistic regression gets `log1p` and `StandardScaler` inside a Pipeline. HistGradientBoosting has early stopping off, because its internal random split would break the time order. XGBoost and CatBoost are not used: HistGradientBoosting did not beat the forest by enough to justify a new library.

| Model (settings from fold A) | BA 10 Nov | AUC | BA with fold-A threshold |
|---|---|---|---|
| always no churn | 0.500 | – | – |
| rule: sessions ≥ 2 | 0.620 | 0.660 | 0.620 |
| decision tree (depth 5) | 0.640 | 0.677 | 0.614 |
| random forest (depth 6, min_leaf 20) | 0.646 | 0.691 | 0.644 |
| **logistic regression (C = 0.01)** | **0.647** | 0.686 | 0.633 |
| **gradient boosting (100 rounds, 15 leaves)** | **0.649** | 0.691 | 0.649 |

- **Findings:**
  - All models are within about 1 point, so the limit is the signal in the features, not the algorithm.
  - Boosting gets worse with more rounds or leaves (it overfits a weak signal).
  - Logistic regression is our explainable main model, and gradient boosting the best-score model.
- **Open:**
  - On test, the share of flagged users is about 1.3 times the validation share (LR 56% vs 42%, boosting 47% vs 36%), consistent with test users being more active. The real test score may differ from validation.
  - Ideas to improve: longer windows (drop the 11 Oct cutoff to allow 14-day windows), features about each user's longer history.
