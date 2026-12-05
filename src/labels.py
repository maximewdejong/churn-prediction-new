"""Build churn labels: one row per (user, cutoff), as decided in DECISION_LOG.md (Scheme B)."""

import pandas as pd

CHURN_PAGE = "Cancellation Confirmation"
LABEL_WINDOW_DAYS = 10
TRAIN_CUTOFFS = ["2018-10-11", "2018-10-21", "2018-10-31"]
VALIDATION_CUTOFF = "2018-11-10"
EVENT_COLUMNS = ["userId", "time", "page"]


def load_events(path, columns=EVENT_COLUMNS):
    """Read only the needed columns of a parquet event file."""
    # Reading 3 columns instead of all 20 keeps memory low (train has 17.5M rows).
    return pd.read_parquet(path, columns=columns)


def user_key_dates(events):
    """Return, per user, the first event time and the first cancellation time (NaT if none)."""
    first_event = events.groupby("userId")["time"].min()
    cancellations = events[events["page"] == CHURN_PAGE]
    churn_time = cancellations.groupby("userId")["time"].min()

    dates = pd.DataFrame({"first_event": first_event})
    dates["churn_time"] = churn_time  # aligned on userId; users who never churn get NaT
    return dates


def labels_at_cutoff(dates, cutoff):
    """Label eligible users at one cutoff: churn = cancels within LABEL_WINDOW_DAYS after it."""
    cutoff = pd.Timestamp(cutoff)
    window_end = cutoff + pd.Timedelta(days=LABEL_WINDOW_DAYS)

    # Eligible = seen before the cutoff and not already gone, like every test user at 20 Nov.
    seen_before = dates["first_event"] < cutoff
    already_churned = dates["churn_time"] < cutoff
    eligible = dates[seen_before & ~already_churned]

    churns_in_window = (eligible["churn_time"] >= cutoff) & (eligible["churn_time"] < window_end)

    labels = pd.DataFrame({"userId": eligible.index, "cutoff": cutoff})
    labels["churn"] = churns_in_window.astype(int).to_numpy()
    return labels


def make_labels(events, cutoffs):
    """Stack the labels of several cutoffs into one table (userId, cutoff, churn)."""
    dates = user_key_dates(events)
    tables = []
    for cutoff in cutoffs:
        tables.append(labels_at_cutoff(dates, cutoff))
    return pd.concat(tables, ignore_index=True)


def summarise_labels(labels):
    """Count rows, churners and churn rate per cutoff, to check against the decision log."""
    summary = labels.groupby("cutoff")["churn"].agg(rows="count", churners="sum")
    summary["rate"] = summary["churners"] / summary["rows"]
    return summary
