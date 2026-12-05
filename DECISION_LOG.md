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

---

## 2026-12-05 — First Kaggle submissions (public leaderboard)
**Status:** Result

| File | Validation BA (10 Nov) | Kaggle public score | Gap | Share flagged on test |
|---|---|---|---|---|
| `logistic_regression.csv` | 0.647 | **0.618** | −0.029 | 56% |
| `gradient_boosting.csv` | 0.649 | **0.631** | −0.018 | 47% |

- **Reading:**
  - Both scores are a little below validation, as expected after the activity shift between validation and test (notebook 02).
  - Logistic regression drops more. It also flags more test users (56% vs 42% on validation), so the threshold that was best on 10 Nov is probably too low for the more active test users.
- **Caution on noise:** test has about 2,900 users, so at 4–5% churn there are only about 130 churners, and the public leaderboard uses just part of them. With so few churners, one score can move by a few points by chance. The 1.3-point gap between the two models is within that noise. Do not tune on the public score.
- **Open:**
  - Which two submissions to select as final before the deadline (10 Dec).
  - Whether to improve features (14-day windows, longer-history features) and/or make the threshold more robust to the activity shift.

---

## 2026-12-05 — Improvements tested (notebook 04): adopt 14-day windows
**Status:** Decided (Maxime), Keo to review

All three ideas were tested on our time-based folds, with validation on the same 10 Nov rows, never by trying them on Kaggle.

| Run (validation 10 Nov) | LR BA | Boosting BA | Boosting AUC |
|---|---|---|---|
| v1: 7-day window, cutoffs 11/21/31 Oct (notebook 03) | 0.647 | 0.649 | 0.691 |
| v1: 7-day window, cutoffs 21/31 Oct only (control) | 0.643 | 0.642 | 0.681 |
| **v2: 14-day window, cutoffs 21/31 Oct** | **0.659** | **0.667** | **0.719** |
| v3: v2 + 4 history features | 0.657 | 0.665 | 0.714 |

1. **14-day windows: adopted.** They add about 1.5–2 points of balanced accuracy and 0.02–0.03 AUC for every model except the single tree. The control run shows the gain comes from the longer window, not from dropping 11 Oct. **This replaces Scheme B's 11 Oct cutoff:** training cutoffs are now 21 + 31 Oct (2,269 churners with 10 Nov), and fold A is train 21 Oct → check 31 Oct.
2. **History features (week-over-week songs, plan changes and submitted downgrades/upgrades over 20 days): rejected.** No gain. The 14-day counts already carry this information.
3. **Same-share threshold: rejected.** No consistent gain: sometimes ±0.02, and within 0.001 for the submitted models. We keep the simpler probability threshold chosen on 10 Nov.

- **New submissions:** `submissions/v2_logistic_regression.csv` (C = 0.1, threshold 0.52, 43% of test flagged) and `submissions/v2_gradient_boosting.csv` (100 rounds, 15 leaves, threshold 0.42, 54% flagged).
- **Open:**
  - Kaggle public scores of the v2 files.
  - Whether an even longer window (up to 20 days, the most every cutoff from 21 Oct has) helps further.
  - Notebook 01's Scheme B description is now partly outdated. The decision log is the reference, and notebook 04 explains the change.

---

## 2026-12-05 — Event order: trigger pages (notebook 05)
**Status:** Decided (Maxime), Keo to review

- **Finding:** Users only ever reach `Cancel` right after one of four pages:

  | Page | Times right before Cancel | Share of visits followed by Cancel (before 21 Oct) |
  |---|---|---|
  | Downgrade | 1,788 | 1.39% |
  | Roll Advert | 1,300 | 0.47% |
  | Settings | 714 | 0.74% |
  | Thumbs Down | 469 | 0.30% |

  Each visit to these pages is a "chance" to cancel, which explains why active users churn more.
- **Decision:** Feature version **v4** = v2 plus three features:
  - `trigger_risk`: the 14-day count of each trigger page × its rate, summed
  - `adverts` and `thumbs_down`: 14-day raw counts
  - The rates are estimated only on events before 21 Oct and are reused unchanged for test, so there is no leakage.
- **Results (10 Nov):**

  | Model | v2 BA | v4 BA |
  |---|---|---|
  | logistic regression | 0.659 | 0.662 |
  | decision tree | 0.635 (depth 3) | **0.660** (depth 4) |
  | random forest | 0.663 | 0.660 |
  | gradient boosting | 0.667 | 0.668 |

  - `trigger_risk` is the strongest single feature (AUC 0.694, and 0.601 among users with similar activity, vs 0.550 for sessions).
  - The strong models gain little, because they already used the same pages. The small tree gains 2.5 points.
- **Rejected order signals (AUC among users with similar activity ≈ 0.47–0.555):**
  - song skips: none exist, every song plays fully
  - how sessions end; advert then logout; thumbs down then session end
  - gaps between sessions; last session vs average
  - night listening; platform
  - songs per session; session length
- **Conclusion:** We are close to the ceiling of this data (AUC about 0.72). Cancelling is a rare random step per trigger visit, so further feature work is unlikely to gain more than a point.
- **New submissions:** `submissions/v4_logistic_regression.csv` (C = 0.01, threshold 0.47, 50% flagged) and `submissions/v4_gradient_boosting.csv` (100 rounds, 15 leaves, threshold 0.41, 54% flagged).
- **Open:**
  - Kaggle public scores of v2 and v4 (please record the exact numbers).
  - Final choice of 2 submissions before 10 Dec.
