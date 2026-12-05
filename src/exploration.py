"""Helpers for notebook 01: describe the data and compare churners with non-churners."""

import pandas as pd

LOOKBACK_DAYS = 7  # must fit in the 10 days of history before the 11 Oct cutoff
PAGES_TO_COMPARE = [
    "NextSong", "Thumbs Up", "Thumbs Down", "Add to Playlist", "Add Friend",
    "Roll Advert", "Downgrade", "Help", "Error",
]
SONG_COLUMNS = ["song", "artist", "length"]


def dataset_overview(events):
    """Summarise an event table: number of events, users, and first/last event time."""
    return pd.Series({
        "events": len(events),
        "users": events["userId"].nunique(),
        "first event": events["time"].min(),
        "last event": events["time"].max(),
    })


def events_in_lookback(events, cutoff, days=LOOKBACK_DAYS):
    """Keep only the events in the `days` days just before the cutoff (cutoff excluded)."""
    cutoff = pd.Timestamp(cutoff)
    start = cutoff - pd.Timedelta(days=days)
    in_window = (events["time"] >= start) & (events["time"] < cutoff)
    return events[in_window]


def page_counts(window_events, pages=PAGES_TO_COMPARE):
    """Count, per user, how many times each page was visited in the window."""
    selected = window_events[window_events["page"].isin(pages)]
    counts = pd.crosstab(selected["userId"], selected["page"])
    # crosstab drops pages nobody visited; add them back as zero columns.
    return counts.reindex(columns=pages, fill_value=0)


def activity_at_cutoff(events, labels, cutoff, days=LOOKBACK_DAYS):
    """Build one row per eligible user at a cutoff: page counts, active days, paid flag, churn."""
    window = events_in_lookback(events, cutoff, days)
    counts = page_counts(window)
    days_of_events = window["time"].dt.floor("D")
    active_days = days_of_events.groupby(window["userId"]).nunique()
    last_level = window.sort_values("time").groupby("userId")["level"].last()

    rows = labels[labels["cutoff"] == pd.Timestamp(cutoff)].set_index("userId")
    rows = rows.join(counts).join(active_days.rename("active days"))
    rows["paid"] = (last_level.reindex(rows.index) == "paid").astype(int)
    # Eligible users with no event in the window simply had zero activity.
    rows = rows.fillna(0)

    registration = events.groupby("userId")["registration"].first()
    tenure = pd.Timestamp(cutoff) - registration.reindex(rows.index)
    rows["days since registration"] = tenure.dt.days
    return rows.reset_index()


def compare_churners(table, columns):
    """Mean of each column for churners vs non-churners, and their ratio."""
    means = table.groupby("churn")[columns].mean().T
    means.columns = ["non-churners", "churners"]
    means["ratio churn / non-churn"] = means["churners"] / means["non-churners"]
    return means.sort_values("ratio churn / non-churn")


def missing_share(events):
    """Share of missing values per column, largest first."""
    return events.isna().mean().sort_values(ascending=False)


def pages_with_missing_song(events):
    """Count events per page where song, artist and length are all missing."""
    all_missing = events[SONG_COLUMNS].isna().all(axis=1)
    return events.loc[all_missing, "page"].value_counts()
